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
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
from opentelemetry.sdk.trace.export import SpanExporter
from sqlalchemy import text

from switchyard.cache.responses import ExactCache, SemanticCache
from switchyard.context.compaction import CompactionStore
from switchyard.context.estimates import TokenizerRegistry, TokenizerSpecLike
from switchyard.context.sessions import HitModel, SessionStore
from switchyard.core.clock import Clock, SystemClock, utc_iso
from switchyard.core.config import AppConfig, ProviderConfig, SwitchyardConfig
from switchyard.core.config_load import config_hash, resolve_app
from switchyard.core.errors import ConfigError
from switchyard.core.ids import IdGenerator, secure_ids
from switchyard.core.rng import derive_seed
from switchyard.core.types import ModelCapabilities
from switchyard.cost.catalog import Catalog
from switchyard.cost.length_model import LengthModel
from switchyard.execution import observe
from switchyard.execution.feedback import AuditBudget, RepeatWatch, load_labels
from switchyard.execution.governance import Governance
from switchyard.execution.roles import NewRoleWatch, RoleWatch
from switchyard.execution.speeds import Speeds, load_speeds
from switchyard.execution.verifiers import LogprobCalibration
from switchyard.governance.leases import new_lease_id
from switchyard.local.capacity import (
    CapacityController,
    CapacityRule,
    SavingsMeter,
    ScriptCapacity,
)
from switchyard.local.latency_model import LocalLatencyModel, from_fake_profile, load_latency
from switchyard.local.replicas import PrefixIndex
from switchyard.local.residency import (
    EngineSleepControl,
    HttpSleepControl,
    ResidencyGroup,
    SleepControl,
    Sleeper,
)
from switchyard.local.scraper import Scraper, metrics_url
from switchyard.providers.anthropic import AnthropicAdapter
from switchyard.providers.base import ProviderAdapter
from switchyard.providers.fake.engine import FakeEngine
from switchyard.providers.fake.profile import load_profile
from switchyard.providers.fake.provider import FakeProvider
from switchyard.providers.openai_compat import OpenAICompatAdapter
from switchyard.providers.openai_responses import OpenAIResponsesAdapter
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
from switchyard.routing.predictors.prior import ruled_prior
from switchyard.routing.recognize import Recognizer
from switchyard.routing.tasks import load_classifier
from switchyard.routing.virtual import all_policies
from switchyard.telemetry.ledger.db import make_engine, sqlite_path
from switchyard.telemetry.ledger.migrate import migrate
from switchyard.telemetry.ledger.writer import LedgerWriter
from switchyard.telemetry.logging import get_logger
from switchyard.telemetry.metrics import Metrics
from switchyard.telemetry.tracing import Tracing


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
    # Where finished spans go instead of OTLP, such as a test's in-memory exporter.
    span_exporter: SpanExporter | None = None
    # What makes lease ids, such as a seeded maker when two runs must send the same requests,
    # because a session's prompt-cache key names its lease.
    lease_ids: Callable[[], str] = new_lease_id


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
        config_path: str | Path | None = None,
        config_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        self.config = config
        self.catalog = catalog
        # The file the config came from, which a watcher reloads when it changes, and the
        # sections the command line set, which every reload keeps (design section 12.10).
        self.config_path = Path(config_path) if config_path is not None else None
        self.config_overrides: dict[str, Any] = dict(config_overrides or {})
        # What restarts the process for a change a running gateway cannot apply, which
        # `switchyard serve` sets, and whether a restart is already under way.
        self.on_restart: Callable[[str], None] | None = None
        self.restart_pending = False
        self.clock = clock or SystemClock()
        self.ids = ids or secure_ids(self.clock)
        self.env = dict(os.environ) if env is None else dict(env)
        self.wiring = wiring or Wiring()
        self.run_migrations = run_migrations
        self.metrics = Metrics()
        self.tracing = Tracing(config.telemetry.tracing, exporter=self.wiring.span_exporter)
        self.config_hash = config_hash(config)
        self.log = get_logger(component="gateway")
        self.db = make_engine(config.storage.db_url)
        self.ledger = LedgerWriter(self.db, metrics=self.metrics, enabled=config.storage.ledger)
        self.governance = Governance(
            config, sqlite_path(config.storage.db_url), lease_ids=self.wiring.lease_ids
        )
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
        # Every acceptance label the ledger holds moves the prior predictor,
        # loaded when the gateway starts and added as each one arrives, so
        # with no labels yet it runs on the catalog's priors alone. One label
        # at a time is counted, so that none replaces a newer count.
        self.prior = prior = ruled_prior(catalog.entries, config.router.prior)
        self.label_lock = asyncio.Lock()
        root = Path(config.router.artifacts_dir)
        specs = {p.predictor for p in all_policies(config.policies).values()}
        self.router = Router(
            bandit_root=root / "lin_ts",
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
        self.speeds = Speeds(catalog)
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
        self.repeats = RepeatWatch()
        self.audit_budget = AuditBudget()
        self.recognizer = Recognizer(self.env.get("SWITCHYARD_KEY_PEPPER", ""))
        self.roles = RoleWatch()
        self.new_roles = NewRoleWatch()
        self.scraper = Scraper(httpx.AsyncClient())
        self.residency = self._residency_groups()
        self.router.local_latency = self._local_latency()
        self.prefix_indexes: dict[str, PrefixIndex] = {}
        self.replicated = self._replicated_models()
        self.savings: dict[str, SavingsMeter] = {}
        self.capacity: dict[str, CapacityController] = {}
        self.capacity_scripts: ScriptCapacity | None = None
        self._capacity_setup()
        # The JSON of each small value as last saved, so an unchanged one is not written again.
        self.saved_state: dict[str, str] = {}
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

    def build_adapter(self, provider: ProviderConfig) -> ProviderAdapter:
        """An adapter for a provider, whether or not the gateway may spend money there."""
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
        if provider.kind in ("openai_compat", "openai_responses"):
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
            # The Responses API is OpenAI's own, so its adapter takes OpenAI's profile (ADR 0028).
            responses = provider.kind == "openai_responses"
            build = OpenAIResponsesAdapter if responses else OpenAICompatAdapter
            return build(
                provider.id,
                base_url=provider.base_url,
                profile=get_profile("openai" if responses else provider.profile),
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
            adapters[provider.id] = self.build_adapter(provider)
        return adapters

    def apply_config(self, config: SwitchyardConfig) -> None:
        """Swap in a reloaded config whose changes a running gateway can take (ADR 0029).

        Each request resolves its app's settings once, when it starts, so one in
        flight keeps them, while a request that starts after the swap resolves
        them afresh from the new config.
        """
        policies_changed = config.policies != self.config.policies
        self.config = config
        self.governance.config = config
        self._apps = {}
        self.config_hash = config_hash(config)
        if policies_changed:
            self.governance.register_policies()

    @property
    def label_stats(self) -> LabelStats:
        return self.prior.stats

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
        self.governance.start()
        await self.ledger.start()
        if self.config.storage.ledger:
            await load_labels(self)
            await load_speeds(self)
            # Sessions, caches and daily counters from before a restart (design section 12.10).
            from switchyard.execution.state import load_state  # it imports this module

            await load_state(self)
            self._tasks.append(asyncio.create_task(self._persist(), name="state"))
        await self._load_tokenizers()
        self._tasks.append(asyncio.create_task(watch_loop_lag(self._on_lag), name="loop-lag"))
        self._tasks.append(asyncio.create_task(self._probe_health(), name="health-prober"))
        self._tasks.append(asyncio.create_task(self._scrape(), name="metrics-scraper"))
        self._tasks.append(asyncio.create_task(self._govern(), name="governance"))
        if self.config.telemetry.metrics.enabled:
            self._tasks.append(asyncio.create_task(self._observe(), name="gauges"))
        if self.config_path is not None:
            from switchyard.execution.reload import watch_config  # it imports this module

            self._tasks.append(asyncio.create_task(watch_config(self), name="config-watch"))
        if self.config.storage.nightly.enabled and self.config.storage.ledger:
            from switchyard.execution.nightly import nightly_loop  # it imports this module

            self._tasks.append(asyncio.create_task(nightly_loop(self), name="nightly"))
        anchor = (
            self.governance.db_path.parent / "audit_anchor.txt" if self.governance.db_path else None
        )
        if anchor is not None:
            self._tasks.append(
                asyncio.create_task(self.governance.anchor_daily(anchor), name="audit-anchor")
            )
        if self.capacity_scripts is not None:
            missing = self.capacity_scripts.missing()
            if missing:
                raise ConfigError(
                    "capacity control is on in script mode, but "
                    f"{', '.join(missing)} is missing or not executable (design section 10.9)"
                )
            self._tasks.append(asyncio.create_task(self._control_capacity(), name="capacity"))
        for group in {id(g): g for g in self.residency.values()}.values():
            for member in group.models:
                if member != group.awake:
                    await group.control.sleep(member)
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

    def backend_load(self, provider_id: str, model: str) -> tuple[int, int, float, bool]:
        """Running, waiting, KV-cache use and sleep state of a local backend, freshest source first.

        An in-process fake reports its own queue, a scraped backend reports its
        last scrape, and the gateway's in-flight count, which is fresher than
        any scrape, is a floor on what is running (design section 10.4).
        """
        inflight = self.admission.backend_inflight.get(provider_id, 0)
        engine = self.fake_engines.get(provider_id)
        if engine is not None and model in engine.state:
            state = engine.state[model]
            return max(state.running, inflight), state.waiting, engine.kv_usage(model), state.asleep
        group = self.residency.get(provider_id)
        sleeping = group is not None and not group.is_awake(provider_id)
        scraped = self.scraper.latest(provider_id, model)
        if scraped is not None:
            return (
                max(scraped.running, inflight),
                scraped.waiting,
                scraped.kv_usage,
                scraped.asleep or sleeping,
            )
        return inflight, 0, 0.0, sleeping

    def wake_s(self, provider_id: str, model: str) -> float:
        """How long a sleeping backend takes to wake, which a fake's profile states and a real one measures."""
        engine = self.fake_engines.get(provider_id)
        if engine is not None and model in engine.profile.models:
            return engine.profile.models[model].sleep.wake_ms / 1000.0
        group = self.residency.get(provider_id)
        default = self.config.local.residency.default_wake_s
        return group.wake_s.get(provider_id, default) if group is not None else default

    def _capacity_setup(self) -> None:
        """A savings meter and controller per rented local backend, when script mode is on."""
        cfg = self.config.local.capacity
        if not cfg.enabled or cfg.mode != "script":
            return
        if cfg.reference_model is None or self.catalog.get(cfg.reference_model) is None:
            raise ConfigError(
                "capacity control in script mode needs `local.capacity.reference_model`, an API "
                "model in the catalog, to price the spend a rented GPU saves"
            )
        for p in self.config.providers:
            if p.local and p.payment is not None and p.payment.mode == "rented_hourly":
                rule = CapacityRule(
                    price_usd_per_hour=p.payment.fixed_usd_per_hour,
                    margin_usd_per_hour=cfg.margin_usd_per_hour,
                    cold_start_s=p.payment.cold_start_s,
                )
                self.savings[p.id] = SavingsMeter()
                self.capacity[p.id] = CapacityController(rule, idle_minutes=cfg.idle_minutes)
        self.capacity_scripts = ScriptCapacity(Path(cfg.start_script), Path(cfg.stop_script))

    async def _control_capacity(self) -> None:
        """Start or stop each rented backend by the rule, through the owner's scripts."""
        assert self.capacity_scripts is not None
        while True:
            await asyncio.sleep(self.config.local.capacity.check_interval_s)
            now = self.clock.monotonic()
            for provider_id, controller in self.capacity.items():
                adapter = self.adapters.get(provider_id)
                try:
                    up = adapter is not None and (await adapter.health()).ok
                except Exception:
                    up = False
                saved = self.savings[provider_id].per_hour(now)
                action = controller.decide(now, saved, up)
                if action != "hold":
                    self.log.info(
                        "capacity.action",
                        provider=provider_id,
                        action=action,
                        saved_usd_per_hour=round(saved, 4),
                    )
                    self.governance.audit_append(
                        "system", f"capacity.{action}", provider_id, {"saved_usd_per_hour": saved}
                    )
                    await self.capacity_scripts.run(action)

    def prefix_index(self, provider_id: str) -> PrefixIndex:
        return self.prefix_indexes.setdefault(provider_id, PrefixIndex())

    def _replicated_models(self) -> set[str]:
        """Models served by more than one enabled local backend, the only ones replica scoring orders."""
        counts: dict[str, int] = {}
        for binding in self.config.models:
            provider = self.config.provider(binding.provider)
            if binding.enabled and provider is not None and provider.local:
                counts[binding.id] = counts.get(binding.id, 0) + 1
        return {model for model, n in counts.items() if n > 1}

    def _residency_groups(self) -> dict[str, ResidencyGroup]:
        """One group per `residency_group`, keyed by each member backend, when residency is on."""
        cfg = self.config.local.residency
        if not cfg.enabled:
            return {}
        members: dict[str, list[str]] = {}
        for p in self.config.providers:
            if p.local and p.residency_group and p.id in self.adapters:
                members.setdefault(p.residency_group, []).append(p.id)
        out: dict[str, ResidencyGroup] = {}
        for ids in members.values():
            engines = {pid: self.fake_engines[pid] for pid in ids if pid in self.fake_engines}
            control: SleepControl
            if len(engines) == len(ids):
                control = EngineSleepControl(dict[str, Sleeper](engines))
            else:
                control = ProviderSleepControl(self, ids)
            group = ResidencyGroup(
                models=ids,
                control=control,
                awake=ids[0],
                max_drain_s=cfg.max_drain_s,
                measure=len(engines) < len(ids),
                on_switch=self._residency_switched,
            )
            out.update(dict.fromkeys(ids, group))
        return out

    def _residency_switched(self, old: str, new: str) -> None:
        self.governance.audit_append("system", "residency.switch", new, {"from": old})

    def serving(self, provider_id: str) -> AbstractAsyncContextManager[None]:
        """Hold a backend awake for one attempt, switching its residency group to it when it sleeps."""
        group = self.residency.get(provider_id)
        return group.serving(provider_id) if group is not None else contextlib.nullcontext()

    def _local_latency(self) -> dict[str, LocalLatencyModel]:
        """Latency models for local models, measured ones from M11 where they exist and a fake's own
        profile otherwise, so routing sees a local queue as it grows."""
        out: dict[str, LocalLatencyModel] = {}
        for binding in self.config.models:
            provider = self.config.provider(binding.provider)
            if provider is None or not provider.local or binding.id in out:
                continue
            measured = load_latency(Path(self.config.router.artifacts_dir), binding.id)
            if measured is not None:
                out[binding.id] = measured
                continue
            engine = self.fake_engines.get(provider.id)
            if engine is not None and binding.id in engine.profile.models:
                out[binding.id] = from_fake_profile(engine.profile.models[binding.id])
        return out

    async def _scrape(self) -> None:
        """Scrape every local backend that is not an in-process fake, once per interval."""
        targets = [
            (p.id, url)
            for p in self.config.providers
            if p.local
            and p.id in self.adapters
            and p.id not in self.fake_engines
            and (url := metrics_url(p.base_url, p.metrics_url)) is not None
        ]
        while True:
            for provider_id, url in targets:
                await self.scraper.scrape(provider_id, url, self.clock.monotonic())
            await asyncio.sleep(self.config.local.scrape_interval_s)

    async def _persist(self) -> None:
        """Save what changed in the sessions, caches and daily counters every few seconds."""
        from switchyard.execution.state import save_state  # it imports this module

        while True:
            await asyncio.sleep(self.config.storage.state_flush_s)
            try:
                await save_state(self)
            except Exception as exc:  # a lost save costs cache hits after a restart, nothing more
                self.log.warning("state.save_failed", error=type(exc).__name__)

    async def _govern(self) -> None:
        """Re-read policy stages every few seconds, step the pacing controller every minute and
        relearn the traffic curve from the ledger every day."""
        last_pace = self.clock.monotonic()
        last_curve: float | None = None
        while True:
            await asyncio.sleep(self.config.lifecycle.refresh_s)
            self.governance.refresh()
            now = self.clock.monotonic()
            if last_curve is None or now - last_curve >= 86_400.0:
                last_curve = now
                with contextlib.suppress(Exception):
                    self.governance.traffic_curve = await self._traffic_curve()
            if now - last_pace >= self.config.pacing.interval_s:
                last_pace = now
                self.governance.pace()

    async def _observe(self) -> None:
        """Set the state gauges, such as budget spend and backend queues, every few seconds."""
        while True:
            with contextlib.suppress(Exception):  # a gauge left stale never fails a request
                observe.refresh(self)
            await asyncio.sleep(self.config.telemetry.metrics.refresh_s)

    async def _traffic_curve(self) -> list[float]:
        """Requests by hour of the week over the last four weeks, or nothing before a week of history."""
        since = utc_iso(self.clock.now() - timedelta(days=28))
        async with self.db.connect() as conn:
            first = (await conn.execute(text("SELECT MIN(received_at) FROM requests"))).scalar()
            if first is None or str(first) > utc_iso(self.clock.now() - timedelta(days=7)):
                return []
            rows = (
                await conn.execute(
                    text(
                        "SELECT strftime('%w', received_at), strftime('%H', received_at), COUNT(*) "
                        "FROM requests WHERE received_at >= :since GROUP BY 1, 2"
                    ),
                    {"since": since},
                )
            ).fetchall()
        curve = [0.0] * 168
        for dow, hour, count in rows:
            # SQLite counts weekdays from Sunday, and the curve from Monday.
            curve[((int(dow) + 6) % 7) * 24 + int(hour)] = float(count)
        return curve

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
        if self.started and self.config.storage.ledger:
            from switchyard.execution.state import save_state  # it imports this module

            try:
                await save_state(self)
            except Exception as exc:  # the stop goes on, and a restart starts colder
                self.log.warning("state.save_failed", error=type(exc).__name__)
        await self.ledger.stop()
        for adapter in self.adapters.values():
            with contextlib.suppress(Exception):
                await adapter.aclose()
        self.embeddings.close()
        await self.scraper.client.aclose()
        self.tracing.shutdown()
        await self.db.dispose()
        self.governance.close()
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


@dataclass
class ProviderSleepControl:
    """vLLM's sleep endpoints on each member backend of a residency group."""

    gw: Gateway
    members: list[str]

    def _control(self, provider_id: str) -> HttpSleepControl:
        provider = self.gw.config.provider(provider_id)
        base = (provider.base_url or "").rstrip("/") if provider else ""
        return HttpSleepControl(self.gw.scraper.client, base.removesuffix("/v1"))

    async def sleep(self, model: str) -> None:
        await self._control(model).sleep(model)

    async def wake(self, model: str) -> None:
        await self._control(model).wake(model)
