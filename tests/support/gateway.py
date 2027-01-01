"""Builders for test gateways backed by in-process fakes, reached over ASGI without sockets."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from switchyard.api.app import create_app
from switchyard.api.keys import KeyStore
from switchyard.core.clock import Clock
from switchyard.core.config import SwitchyardConfig
from switchyard.core.config_load import deep_merge, parse_config
from switchyard.cost.catalog import load_catalog
from switchyard.execution.gateway import Gateway, Wiring

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "catalog" / "models.yaml"
FAST_PROFILE = ROOT / "tests" / "fixtures" / "fake_profiles" / "fast.yaml"
DEFAULT_PROFILE = ROOT / "tests" / "fixtures" / "fake_profiles" / "default.yaml"
PEPPER = "test-pepper-not-a-secret"


def fake_config_dict(
    tmp_path: Path, *, auth: str = "none", profile: Path = FAST_PROFILE
) -> dict[str, Any]:
    return {
        "version": 1,
        "seed": 1234,
        "auth": {"mode": auth},
        "storage": {
            "db_url": f"sqlite+aiosqlite:///{tmp_path}/switchyard.db",
            "nightly": {
                "export_dir": str(tmp_path / "exports"),
                "reports_dir": str(tmp_path / "reports"),
            },
        },
        "telemetry": {"logging": {"level": "warning", "file": None}},
        "catalog": str(CATALOG),
        "providers": [
            {"id": "fake-local", "kind": "fake", "profile_file": str(profile), "local": True},
            {"id": "fake-api", "kind": "fake", "profile_file": str(profile), "local": False},
        ],
        "models": [
            {"id": "fake/small", "provider": "fake-local"},
            {"id": "fake/large", "provider": "fake-api"},
        ],
        "apps": {"default": {}, "eval": {"cache": {"exact": False, "semantic": False}}},
        "router": {"embedder": {"model": "hash"}, "artifacts_dir": str(tmp_path / "artifacts")},
        # Judge audits sample live traffic, so tests turn them on only when they test them.
        "evals": {"judge_audit_rate": 0.0},
    }


def fake_config(
    tmp_path: Path,
    *,
    auth: str = "none",
    overrides: dict[str, Any] | None = None,
    profile: Path = FAST_PROFILE,
) -> SwitchyardConfig:
    raw = fake_config_dict(tmp_path, auth=auth, profile=profile)
    if overrides:
        raw = deep_merge(raw, overrides)
    return parse_config(raw, env={})


@dataclass
class GatewayHarness:
    gateway: Gateway
    client: httpx.AsyncClient
    keys: KeyStore | None
    key: str | None

    def headers(self) -> dict[str, str]:
        return {"authorization": f"Bearer {self.key}"} if self.key else {}


@asynccontextmanager
async def gateway_harness(
    tmp_path: Path,
    *,
    auth: str = "none",
    overrides: dict[str, Any] | None = None,
    config: SwitchyardConfig | None = None,
    clock: Clock | None = None,
    wiring: Wiring | None = None,
    profile: Path = FAST_PROFILE,
) -> AsyncIterator[GatewayHarness]:
    cfg = config or fake_config(tmp_path, auth=auth, overrides=overrides, profile=profile)
    gateway = Gateway(cfg, load_catalog(cfg.catalog), clock=clock, env={}, wiring=wiring)
    keys = (
        KeyStore(gateway.db, pepper=PEPPER, clock=gateway.clock, ids=gateway.ids)
        if cfg.auth.mode == "keys"
        else None
    )
    app = create_app(gateway, keys)
    await gateway.start()
    key = None
    if keys is not None:
        await keys.load()
    # What the app's lifespan does after the gateway starts, which ASGI transports skip.
    await app.state.sy.ui.restore()
    if keys is not None:
        key, _ = await keys.create(
            "test", allowed_apps=("eval",), scopes=("chat", "feedback", "leases", "admin")
        )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
        try:
            yield GatewayHarness(gateway=gateway, client=client, keys=keys, key=key)
        finally:
            await gateway.stop()
