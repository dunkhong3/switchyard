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
from collections.abc import Mapping
from dataclasses import dataclass, field

import httpx
from sqlalchemy import text

from switchyard.core.clock import Clock, SystemClock
from switchyard.core.config import AppConfig, ProviderConfig, SwitchyardConfig
from switchyard.core.config_load import config_hash, resolve_app
from switchyard.core.errors import ConfigError
from switchyard.core.ids import IdGenerator, secure_ids
from switchyard.core.types import ModelCapabilities
from switchyard.cost.catalog import Catalog
from switchyard.providers.anthropic import AnthropicAdapter
from switchyard.providers.base import ProviderAdapter
from switchyard.providers.fake.engine import FakeEngine
from switchyard.providers.fake.profile import load_profile
from switchyard.providers.fake.provider import FakeProvider
from switchyard.providers.openai_compat import OpenAICompatAdapter
from switchyard.providers.profiles import get_profile
from switchyard.telemetry.ledger.db import make_engine
from switchyard.telemetry.ledger.migrate import migrate
from switchyard.telemetry.ledger.writer import LedgerWriter
from switchyard.telemetry.logging import get_logger
from switchyard.telemetry.metrics import Metrics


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
        self.adapters: dict[str, ProviderAdapter] = self._build_adapters()
        self._apps: dict[str, AppConfig] = {}
        self.started = False
        self.draining = False
        self.inflight = 0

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
                engine = FakeEngine(profile, clock=self.clock, seed=seed)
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
        adapters = dict(self.wiring.adapters)
        for provider in self.config.providers:
            if provider.enabled and provider.id not in adapters:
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
        self.started = True
        self.log.info(
            "gateway.started", providers=sorted(self.adapters), config_hash=self.config_hash
        )

    async def stop(self) -> None:
        self.draining = True
        for _ in range(300):
            if self.inflight == 0:
                break
            await asyncio.sleep(0.1)
        await self.ledger.stop()
        for adapter in self.adapters.values():
            with contextlib.suppress(Exception):
                await adapter.aclose()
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
