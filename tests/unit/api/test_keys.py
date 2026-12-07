from __future__ import annotations

import random
from pathlib import Path

import pytest

from switchyard.api.keys import REFRESH_S, KeyRecord, KeyStore, generate_key, hash_key
from switchyard.core.clock import ManualClock
from switchyard.core.errors import ConfigError
from switchyard.core.ids import IdGenerator
from switchyard.telemetry.ledger.db import make_engine
from switchyard.telemetry.ledger.migrate import migrate


def test_key_format_and_hashing() -> None:
    key = generate_key()
    assert key.startswith("syk_")
    assert len(key) == 4 + 43
    assert hash_key(key, "p1") == hash_key(key, "p1")
    assert hash_key(key, "p1") != hash_key(key, "p2")
    assert len(hash_key(key, "p1")) == 64
    with pytest.raises(ConfigError):
        hash_key(key, "")


def test_record_permissions() -> None:
    record = KeyRecord(
        id="k",
        name="n",
        key_hash="h",
        default_app="a",
        allowed_apps=("b",),
        allowed_models=("fake/*",),
        scopes=("chat",),
    )
    assert record.may_use_app("a")
    assert record.may_use_app("b")
    assert not record.may_use_app("c")
    assert record.may_use_model("fake/small")
    assert not record.may_use_model("anthropic/x")
    assert record.has_scope("chat")
    assert not record.has_scope("admin")


async def test_store_create_verify_revoke_and_refresh(tmp_path: Path) -> None:
    url = f"sqlite+aiosqlite:///{tmp_path}/k.db"
    migrate(url)
    engine = make_engine(url)
    clock = ManualClock()
    store = KeyStore(
        engine, pepper="pep", clock=clock, ids=IdGenerator(clock=clock, rng=random.Random(1))
    )
    await store.load()
    key, record = await store.create("first", allowed_apps=("eval",))
    assert (await store.verify(key)) == record
    assert await store.verify("not-a-key") is None
    assert await store.verify("syk_" + "x" * 43) is None

    other = KeyStore(
        engine, pepper="pep", clock=clock, ids=IdGenerator(clock=clock, rng=random.Random(2))
    )
    key2, record2 = await other.create("made elsewhere")
    clock.advance(2.0)
    assert (await store.verify(key2)) == record2

    assert await store.revoke(record.id)
    assert not await store.revoke(record.id)
    assert await store.verify(key) is None
    listed = await store.list()
    assert [r.name for r in listed] == ["first", "made elsewhere"]
    assert listed[0].revoked_at is not None
    with pytest.raises(ValueError, match="unknown scopes"):
        await store.create("bad", scopes=("root",))
    await engine.dispose()


async def test_a_key_revoked_by_another_process_stops_working(tmp_path: Path) -> None:
    url = f"sqlite+aiosqlite:///{tmp_path}/k.db"
    migrate(url)
    engine = make_engine(url)
    clock = ManualClock()
    gateway = KeyStore(
        engine, pepper="pep", clock=clock, ids=IdGenerator(clock=clock, rng=random.Random(1))
    )
    cli = KeyStore(
        engine, pepper="pep", clock=clock, ids=IdGenerator(clock=clock, rng=random.Random(2))
    )
    await gateway.load()
    key, record = await gateway.create("lost")
    assert (await gateway.verify(key)) == record
    assert await cli.revoke(record.id)
    clock.advance(REFRESH_S / 2)
    assert (await gateway.verify(key)) == record
    clock.advance(REFRESH_S)
    assert await gateway.verify(key) is None
    await engine.dispose()
