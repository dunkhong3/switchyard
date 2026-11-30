"""The servers the conformance suite talks to (design section 20.4).

Under `make smoke` the gateway and two fake backends run as real
subprocesses, and their address and a client key arrive through
`SWITCHYARD_SMOKE_URL` and `SWITCHYARD_SMOKE_KEY_FILE`. Run on its own, the
suite starts the same three servers in background threads on loopback.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from support.gateway import DEFAULT_PROFILE, PEPPER, ROOT
from support.servers import ServerThread
from switchyard.api.app import create_app
from switchyard.api.keys import KeyStore
from switchyard.core.clock import SystemClock
from switchyard.core.config_load import load_config
from switchyard.core.ids import secure_ids
from switchyard.cost.catalog import load_catalog
from switchyard.execution.gateway import Gateway
from switchyard.providers.fake.engine import FakeEngine
from switchyard.providers.fake.profile import load_profile
from switchyard.providers.fake.server import create_fake_app
from switchyard.telemetry.ledger.db import make_engine
from switchyard.telemetry.ledger.migrate import migrate


async def _make_key(db_url: str) -> str:
    engine = make_engine(db_url)
    clock = SystemClock()
    store = KeyStore(engine, pepper=PEPPER, clock=clock, ids=secure_ids(clock))
    key, _ = await store.create("conformance", allowed_apps=("eval", "limited"))
    await engine.dispose()
    return key


@pytest.fixture(scope="session")
def smoke_target(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[str, str]]:
    url = os.environ.get("SWITCHYARD_SMOKE_URL")
    if url:
        yield url, Path(os.environ["SWITCHYARD_SMOKE_KEY_FILE"]).read_text().strip()
        return
    tmp = tmp_path_factory.mktemp("conformance")
    profile = load_profile(DEFAULT_PROFILE).model_copy(update={"time_scale": 0.02})
    fakes = [ServerThread(create_fake_app(FakeEngine(profile))).start() for _ in range(2)]
    db_url = f"sqlite+aiosqlite:///{tmp}/smoke.db"
    env = {
        "SWITCHYARD_SMOKE_DB": db_url,
        "SWITCHYARD_SMOKE_FAKE1": fakes[0].url + "/v1",
        "SWITCHYARD_SMOKE_FAKE2": fakes[1].url + "/v1",
    }
    config = load_config(ROOT / "tests" / "fixtures" / "smoke.yaml", env=env)
    config = config.model_copy(update={"catalog": str(ROOT / config.catalog)})
    migrate(db_url)
    key = asyncio.run(_make_key(db_url))
    gateway = Gateway(config, load_catalog(config.catalog), env={})
    store = KeyStore(gateway.db, pepper=PEPPER, clock=gateway.clock, ids=gateway.ids)
    server = ServerThread(create_app(gateway, store)).start()
    try:
        yield server.url, key
    finally:
        server.stop()
        for fake in fakes:
            fake.stop()
