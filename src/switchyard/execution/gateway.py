"""The gateway, which owns every long-lived component and runs each request through them.

It builds one adapter per enabled provider from the config and catalog,
opens the ledger, and exposes `complete` and `stream`, which the HTTP routes
call with an already parsed canonical request. Later milestones add routing,
governance and reliability as stages inside `execution.pipeline`, while this
class keeps lifecycle and wiring.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import text

from switchyard.cache.responses import ExactCache, SemanticCache
from switchyard.context.compaction import CompactionStore
from switchyard.context.estimates import TokenizerRegistry, TokenizerSpecLike
from switchyard.context.sessions import HitModel, SessionStore
from switchyard.core.clock import Clock, SystemClock
from switchyard.core.config import AppConfig, ProviderConfig, SwitchyardConfig
from switchyard.core.config_load import config_hash, resolve_app
from switchyard.core.errors import ConfigError
from switchyard.core.ids import IdGenerator, secure_ids
from switchyard.core.rng import derive_seed
from switchyard.core.types import ModelCapabilities
from switchyard.cost.catalog import Catalog
from switchyard.cost.length_model import LengthModel
from switchyard.execution.verifiers import LogprobCalibration
from switchyard.providers.anthropic import AnthropicAdapter
from switchyard.providers.base import ProviderAdapter
from switchyard.providers.fake.engine import FakeEngine
from switchyard.providers.fake.profile import load_profile
from switchyard.providers.fake.provider import FakeProvider
from switchyard.providers.openai_compat import OpenAICompatAdapter
from switchyard.providers.profiles import get_profile
from switchyard.reliability.admission import Admission, watch_loop_lag
from switchyard.reliability.breaker import BreakerSettings, CircuitBreaker
from switchyard.reliability.loopguard import LoopGuard, LoopGuardSettings
from switchyard.reliability.ratelimit import ClientLimiter, UpstreamLimiter
from switchyard.reliability.retry import RetryBudget
from switchyard.routing.embed import EmbeddingService, make_embedder
from switchyard.routing.engine import Router
from switchyard.routing.predictors.base import LabelStats
from switchyard.routing.predictors.learned import load_predictor
from switchyard.routing.predictors.prior import PriorPredictor
from switchyard.routing.tasks import load_classifier
from switchyard.routing.virtual import all_policies
from switchyard.telemetry.ledger.db import make_engine
from switchyard.telemetry.ledger.migrate import migrate
from switchyard.telemetry.ledger.writer import LedgerWriter
from switchyard.telemetry.logging import get_logger
from switchyard.telemetry.metrics import Metrics


def load_calibration(root: Path) -> LogprobCalibration:
    """The log-probability calibration the bootstrap promoted, or the uncalibrated default."""
    from switchyard.routing.predictors.artifacts import resolve

    folder = resolve(root, "verifiers@live")
    path = folder / "logprob.json" if folder is not None else None
    if path is None or not path.exists():
        return LogprobCalibration()
    return LogprobCalibration.from_json(path.read_text())


def load_lengths(root: Path) -> LengthModel | None:
    """The output-length model the bootstrap promoted, when there is one."""
    from switchyard.routing.predictors.artifacts import resolve

    folder = resolve(root, "length@live")
    return LengthModel.load(folder) if folder is not None else None


def spending_blocked(env: Mapping[str, str]) -> str | None:
    """Why paid calls are not allowed, or None when both spend flags are set (design rule 1)."""
    if env.get("SWITCHYARD_ALLOW_PAID") != "1":
        return "SWITCHYARD_ALLOW_PAID is not 1"
    try:
        budget = float(env.get("SWITCHYARD_DEV_BUDGET_USD", "0") or "0")
    except ValueError:
        return "SWITCHYARD_DEV_BUDGET_USD is not a number"
    if budget <= 0:
        return "SWITCHYARD_DEV_BUDGET_USD is not above zero"
    return None


@dataclass(frozen=True)
class Principal:
    """Who is calling, as the API layer resolved it from the key."""

    key_id: str
    app: str
    allowed_models: tuple[str, ...] = ("*",)
    budget_ids: tuple[str, ...] = ()
    scopes: tuple[str, ...] = ("chat", "feedback", "leases")


@dataclass
class Wiring:
    """Optional pieces a test can inject instead of the ones built from config."""

    adapters: dict[str, ProviderAdapter] = field(
        default_factory=lambda: dict[str, ProviderAdapter]()
    )
    transports: dict[str, httpx.AsyncBaseTransport] = field(
        default_factory=lambda: dict[str, httpx.AsyncBaseTransport]()
    )
    fake_engines: dict[str, FakeEngine] = field(default_factory=lambda: dict[str, FakeEngine]())


class Gateway:
    def __init__(
        self,
        config: SwitchyardConfig,
        catalog: Catalog,
        *,
        clock: Clock | None = None,
        ids: IdGenerator | None = None,
        env: Mapping[str, str] | None = None,
        wiring: Wiring | None = None,
        run_migrations: bool = True,
    ) -> None:
        self.config = config
        self.catalog = catalog
        self.clock = clock or SystemClock()
        self.ids = ids or secure_ids(self.clock)
        self.env = dict(os.environ) if env is None else dict(env)
        self.wiring = wiring or Wiring()
        self.run_migrations = run_migrations
        self.metrics = Metrics()
        self.config_hash = config_hash(config)
        self.log = get_logger(component="gateway")
        self.db = make_engine(config.storage.db_url)
        self.ledger = LedgerWriter(self.db, metrics=self.metrics)
        self.fake_engines: dict[str, FakeEngine] = dict(self.wiring.fake_engines)
        self.disabled_providers: dict[str, str] = {}
        self.adapters: dict[str, ProviderAdapter] = self._build_adapters()
        self._apps: dict[str, AppConfig] = {}
        self.started = False
        self.draining = False
        self.inflight = 0
        rel = config.reliability
        self.admission = Admission(
            global_max=rel.admission.global_max_inflight,
            shed_lag_s=rel.admission.shed_loop_lag_ms / 1000.0,
        )
        self.loop_guard = LoopGuard(self.clock, LoopGuardSettings(**rel.loop_guard.model_dump()))
        self.client_limits = ClientLimiter(self.clock)
        self.breakers: dict[tuple[str, str], CircuitBreaker] = {}
        self.retry_budgets: dict[str, RetryBudget] = {}
        self.limiters: dict[tuple[str, str], UpstreamLimiter] = {}
        self._tasks: list[asyncio.Task[None]] = []
        self.tokens = TokenizerRegistry(
            {
                model: TokenizerSpecLike(
                    kind=entry.tokenizer.kind,
                    name=entry.tokenizer.name,
                    revision=entry.tokenizer.revision,
                    chars_per_token=entry.tokenizer.chars_per_token,
                )
                for model, entry in catalog.entries.items()
            }
        )
        self.recent: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.recent_limit = 10_000
        embedder = config.router.embedder
        self.embeddings = EmbeddingService(
            make_embedder(embedder.model, embedder.threads),
            max_items=embedder.micro_batch.max_items,
            max_wait_ms=embedder.micro_batch.max_wait_ms,
            cache_size=embedder.cache_size,
            threads=embedder.threads,
        )
        # Acceptance labels arrive from the eval matrix in M6 and online signals
        # later, and until then the prior predictor runs on catalog priors alone.
        self.label_stats = LabelStats()
        prior = PriorPredictor(catalog.entries, self.label_stats)
        root = Path(config.router.artifacts_dir)
        specs = {p.predictor for p in all_policies(config.policies).values()}
        self.router = Router(
            classifier=load_classifier(
                config.router.artifacts_dir,
                config.router.task_classifier,
                self.embeddings.embedder.name,
            ),
            predictor=prior,
            predictors={
                spec: load_predictor(root, spec, prior, self.embeddings.embedder.name)
                for spec in specs
            },
            lengths=load_lengths(root),
        )
        self.verifier_calibration = load_calibration(root)
        sessions = config.sessions
        self.sessions = SessionStore(
            max_sessions=sessions.max_in_memory,
            implicit_ttl_s=sessions.implicit_ttl_s,
            explicit_ttl_s=sessions.explicit_ttl_s,
        )
        self.hit_model = HitModel()
        self.compactions = CompactionStore()
        self.background: set[asyncio.Task[None]] = set()
        self.exact_cache = ExactCache(ttl_s=config.cache.exact.ttl_s)
        self.semantic_cache = SemanticCache(
            threshold=config.cache.semantic.threshold, ttl_s=config.cache.semantic.ttl_s
        )
        for provider_id, adapter in self.adapters.items():
            if hasattr(adapter, "on_headers"):
                adapter.on_headers = self._header_observer(provider_id)  # type: ignore[attr-defined]

    # Reliability state, one object per backend or per backend and model.

    def remember(self, summary: dict[str, Any]) -> None:
        """Keep a finished request's summary for `GET /v1/requests/{id}`, before the ledger has it."""
        self.recent[str(summary["id"])] = summary
        self.recent.move_to_end(str(summary["id"]))
        while len(self.recent) > self.recent_limit:
            self.recent.popitem(last=False)

    def breaker(self, backend: str, model: str) -> CircuitBreaker:
        key = (backend, model)
        breaker = self.breakers.get(key)
        if breaker is None:
            breaker = CircuitBreaker(
                self.clock, BreakerSettings(**self.config.reliability.breaker.model_dump())
            )
            self.breakers[key] = breaker
        return breaker

    def retry_budget(self, backend: str) -> RetryBudget:
        budget = self.retry_budgets.get(backend)
        if budget is None:
            budget = RetryBudget(ratio=self.config.reliability.retries.budget_ratio)
            self.retry_budgets[backend] = budget
        return budget

    def limiter(self, provider_id: str, model: str) -> UpstreamLimiter:
        key = (provider_id, model)
        limiter = self.limiters.get(key)
        if limiter is None:
            provider = self.config.provider(provider_id)
            limits = provider.rate_limits if provider else None
            family = (
                "anthropic" if provider is not None and provider.kind == "anthropic" else "openai"
            )
            limiter = UpstreamLimiter(
                self.clock,
                rpm=limits.rpm if limits else None,
                tpm=limits.tpm if limits else None,
                family=family,
            )
            self.limiters[key] = limiter
        return limiter

    def _header_observer(self, provider_id: str) -> Callable[[str, Mapping[str, str]], None]:
        def observe(model: str, headers: Mapping[str, str]) -> None:
            seen = self.limiter(provider_id, model).observe(headers, now=self.clock.now())
            for kind, value in seen.items():
                self.metrics.ratelimit_remaining.labels(provider_id, model, kind).set(value)

        return observe

    # Wiring.

    def capabilities_for(self, provider_id: str) -> dict[str, ModelCapabilities]:
        caps: dict[str, ModelCapabilities] = {}
        for binding in self.config.models:
            if binding.provider == provider_id and binding.id in self.catalog:
                caps[binding.id] = self.catalog.with_overrides(
                    binding.id, binding.overrides
                ).capabilities
        return caps

    def _build_adapter(self, provider: ProviderConfig) -> ProviderAdapter:
        caps = self.capabilities_for(provider.id)
        if provider.kind == "fake":
            engine = self.fake_engines.get(provider.id)
            if engine is None:
                if not provider.profile_file:
                    raise ConfigError(
                        f"fake provider {provider.id} needs a profile_file",
                        key=f"providers.{provider.id}",
                    )
                profile = load_profile(provider.profile_file)
                seed = provider.seed if provider.seed is not None else profile.seed
                engine = FakeEngine(
                    profile,
                    clock=self.clock,
                    seed=seed,
                    failure_seed=derive_seed(seed, provider.id),
                )
                self.fake_engines[provider.id] = engine
            return FakeProvider(provider.id, engine, caps)
        if provider.kind == "openai_compat":
            if not provider.base_url:
                raise ConfigError(
                    f"provider {provider.id} needs a base_url", key=f"providers.{provider.id}"
                )
            local = provider.local
            timeouts = (
                self.config.reliability.timeouts.local
                if local
                else self.config.reliability.timeouts.api
            )
            return OpenAICompatAdapter(
                provider.id,
                base_url=provider.base_url,
                profile=get_profile(provider.profile),
                api_key=provider.api_key.get_secret_value() if provider.api_key else None,
                capabilities=caps,
                pass_eval_metadata=provider.pass_eval_metadata,
                extra_headers=provider.headers,
                connect_timeout_s=timeouts.connect_s,
                transport=self.wiring.transports.get(provider.id),
            )
        timeouts = (
            self.config.reliability.timeouts.local
            if provider.local
            else self.config.reliability.timeouts.api
        )
        betas = {
            b.id: list(entry.beta_headers)
            for b in self.config.models
            if b.provider == provider.id
            and (entry := self.catalog.get(b.id)) is not None
            and entry.beta_headers
        }
        return AnthropicAdapter(
            provider.id,
            base_url=provider.base_url or "https://api.anthropic.com",
            api_key=provider.api_key.get_secret_value() if provider.api_key else None,
            capabilities=caps,
            beta_headers=betas,
            connect_timeout_s=timeouts.connect_s,
            transport=self.wiring.transports.get(provider.id),
        )

    def _build_adapters(self) -> dict[str, ProviderAdapter]:
        """Adapters for every enabled provider, except paid ones while spending is not allowed.

        Design rule 1 lets a paid call run only when `SWITCHYARD_ALLOW_PAID=1` and
        `SWITCHYARD_DEV_BUDGET_USD` is above zero, so without both a paid provider
        gets no adapter, its models are never candidates, and the reason is kept
        in `disabled_providers` and logged when the gateway starts.
        """
        adapters = dict(self.wiring.adapters)
        blocked = spending_blocked(self.env)
        for provider in self.config.providers:
            if not provider.enabled or provider.id in adapters:
                continue
            if provider.paid and blocked is not None:
                self.disabled_providers[provider.id] = blocked
                continue
            adapters[provider.id] = self._build_adapter(provider)
        return adapters

    def app_settings(self, app: str) -> AppConfig:
        settings = self._apps.get(app)
        if settings is None:
            settings = resolve_app(self.config, app if app in self.config.apps else "default")
            self._apps[app] = settings
        return settings

    # Lifecycle.

    async def start(self) -> None:
        if self.started:
            return
        if self.run_migrations:
            await asyncio.to_thread(migrate, self.config.storage.db_url)
        await self.ledger.start()
        await self._load_tokenizers()
        self._tasks.append(asyncio.create_task(watch_loop_lag(self._on_lag), name="loop-lag"))
        self._tasks.append(asyncio.create_task(self._probe_health(), name="health-prober"))
        self.started = True
        self.log.info(
            "gateway.started", providers=sorted(self.adapters), config_hash=self.config_hash
        )
        for provider_id, reason in sorted(self.disabled_providers.items()):
            self.log.warning("provider.disabled", provider=provider_id, reason=reason)

    async def _load_tokenizers(self) -> None:
        """Load exact tokenizers for enabled models off the event loop, since they may download files."""
        for binding in self.config.models:
            entry = self.catalog.get(binding.id)
            if (
                binding.enabled
                and binding.provider in self.adapters
                and entry is not None
                and entry.tokenizer.kind != "heuristic"
            ):
                await asyncio.to_thread(self.tokens.counter, binding.id)

    def _on_lag(self, lag_s: float) -> None:
        self.admission.observe_lag(lag_s)
        self.metrics.event_loop_lag.set(lag_s)

    async def _probe_health(self) -> None:
        """Probe local backends and feed their breakers, since a local GPU has no other signal (design section 12.3)."""
        interval = self.config.local.health_interval_s
        while True:
            await asyncio.sleep(interval)
            for provider in self.config.providers:
                adapter = self.adapters.get(provider.id)
                if adapter is None or not provider.local or provider.kind == "fake":
                    continue
                try:
                    ok = (await asyncio.wait_for(adapter.health(), timeout=interval)).ok
                except Exception:  # any probe failure counts as an unhealthy backend
                    ok = False
                for binding in self.config.models:
                    if binding.provider == provider.id:
                        breaker = self.breaker(provider.id, binding.id)
                        breaker.record_probe(ok)
                        self.metrics.breaker_state.labels(provider.id, binding.id).set(
                            breaker.gauge
                        )

    async def stop(self) -> None:
        self.draining = True
        for task in self._tasks:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._tasks.clear()
        for _ in range(300):
            if self.inflight == 0:
                break
            await asyncio.sleep(0.1)
        # Background work such as compaction only saves later effort, so it is cancelled.
        for task in list(self.background):
            task.cancel()
        if self.background:
            await asyncio.gather(*self.background, return_exceptions=True)
        await self.ledger.stop()
        for adapter in self.adapters.values():
            with contextlib.suppress(Exception):
                await adapter.aclose()
        self.embeddings.close()
        await self.db.dispose()
        self.started = False
        self.log.info("gateway.stopped")

    async def ready(self) -> tuple[bool, str]:
        if not self.started or self.draining:
            return False, "not started"
        try:
            async with self.db.connect() as conn:
                await conn.execute(text("SELECT 1"))
        except Exception as exc:  # readiness reports any database failure as not ready
            return False, f"database: {type(exc).__name__}"
        for adapter in self.adapters.values():
            with contextlib.suppress(Exception):
                if (await asyncio.wait_for(adapter.health(), timeout=2.0)).ok:
                    return True, "ok"
        return False, "no healthy backend"
