"""A gateway inside the current process for eval runs, and the fake-model config of the smoke suite.

The eval runner and the benchmarks both call the gateway through an
in-memory transport, so a run needs no server and no key. The smoke config
binds the two fake models to fake providers with the default planted
skills, sped up a hundredfold, and gives app 'eval' no limits.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import yaml

from switchyard.api.app import create_app
from switchyard.core.config import AuthConfig, SwitchyardConfig
from switchyard.core.config_load import parse_config
from switchyard.cost.catalog import Catalog, load_catalog
from switchyard.evals.runner import Runner, RunSettings
from switchyard.execution.gateway import Gateway, Wiring
from switchyard.telemetry.logging import configure_logging

SMOKE_PROFILE = Path("tests/fixtures/fake_profiles/default.yaml")


@asynccontextmanager
async def in_process(
    config: SwitchyardConfig,
    catalog: Catalog,
    env: dict[str, str],
    *,
    wiring: Wiring | None = None,
) -> AsyncIterator[httpx.AsyncClient]:
    """A gateway inside this process, reachable only through an in-memory transport, so it needs no key.

    `wiring` swaps in pieces of the gateway, such as a transport that records
    what an adapter sends, which is how the parity check reads the requests.
    """
    # An eval is a batch, so the gateway serving it turns nobody away for
    # event-loop lag, which would only be the runner's own work.
    admission = config.reliability.admission.model_copy(update={"shed_loop_lag_ms": 60_000.0})
    reliability = config.reliability.model_copy(update={"admission": admission})
    config = config.model_copy(update={"auth": AuthConfig(mode="none"), "reliability": reliability})
    configure_logging(config.telemetry.logging.level, config.telemetry.logging.file)
    gateway = Gateway(config, catalog, env=env, wiring=wiring)
    app = create_app(gateway, None)
    await gateway.start()
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(
            transport=transport, base_url="http://eval.local", timeout=600
        ) as client:
            yield client
    finally:
        await gateway.stop()


def smoke_config(folder: Path) -> SwitchyardConfig:
    """Two fake models with the default planted skills, sped up, and an eval app without limits."""
    folder.mkdir(parents=True, exist_ok=True)
    profile: dict[str, Any] = yaml.safe_load(SMOKE_PROFILE.read_text())
    profile["time_scale"] = 0.01
    fast = folder / "fake_profile.yaml"
    fast.write_text(yaml.safe_dump(profile))
    raw = {
        "version": 1,
        "seed": 1234,
        "auth": {"mode": "none"},
        "storage": {"db_url": f"sqlite+aiosqlite:///{folder / 'eval-smoke.db'}"},
        "telemetry": {"logging": {"level": "warning", "file": None}},
        "catalog": "catalog/models.yaml",
        "providers": [
            {
                "id": "fake-local",
                "kind": "fake",
                "profile_file": str(fast),
                "local": True,
                "pass_eval_metadata": True,
            },
            {
                "id": "fake-api",
                "kind": "fake",
                "profile_file": str(fast),
                "pass_eval_metadata": True,
            },
        ],
        "models": [
            {"id": "fake/small", "provider": "fake-local"},
            {"id": "fake/large", "provider": "fake-api"},
        ],
        "apps": {
            "default": {},
            "eval": {
                "cache": {"exact": False, "semantic": False},
                "loop_guard": False,
                "limits": {"rpm": None, "tpm": None, "concurrent": None},
            },
        },
        "router": {"embedder": {"model": "hash"}, "artifacts_dir": str(folder / "artifacts")},
    }
    return parse_config(raw, env={})


def prepare_smoke(out: Path) -> tuple[RunSettings, SwitchyardConfig, Catalog]:
    out.mkdir(parents=True, exist_ok=True)
    config = smoke_config(out)
    settings = RunSettings(
        suites=["smoke"],
        models=["fake/small", "fake/large"],
        out_dir=out,
        cache_path=out / "responses.sqlite",
        spend_path=out / "dev_spend.json",
    )
    return settings, config, load_catalog(config.catalog)


async def run_smoke(settings: RunSettings, config: SwitchyardConfig, catalog: Catalog) -> Any:
    async with in_process(config, catalog, {}) as client:
        return await Runner(settings, config, catalog, client, {}).run()
