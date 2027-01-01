from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, func, select

from switchyard.telemetry.ledger.db import make_engine, sqlite_path, sync_url
from switchyard.telemetry.ledger.migrate import migrate
from switchyard.telemetry.ledger.schema import feedback, metadata, requests
from switchyard.telemetry.ledger.writer import LedgerWriter
from switchyard.telemetry.logging import configure_logging, get_logger, redact_processor
from switchyard.telemetry.metrics import Metrics


def test_migrations_match_the_schema(tmp_path: Path) -> None:
    url = f"sqlite+aiosqlite:///{tmp_path}/m.db"
    migrate(url)
    engine = create_engine(sync_url(url))
    with engine.connect() as conn:
        diffs = compare_metadata(MigrationContext.configure(conn), metadata)
    engine.dispose()
    assert diffs == []


def test_two_ledgers_can_be_migrated_at_once(tmp_path: Path) -> None:
    # Regression: Alembic keeps the running migration in globals, so two gateways that started
    # together in one process altered each other's tables and neither came up.
    urls = [f"sqlite+aiosqlite:///{tmp_path}/{name}.db" for name in ("a", "b", "c", "d")]
    with ThreadPoolExecutor(len(urls)) as pool:
        list(pool.map(migrate, urls))
    for url in urls:
        engine = create_engine(sync_url(url))
        with engine.connect() as conn:
            assert compare_metadata(MigrationContext.configure(conn), metadata) == []
        engine.dispose()


def test_url_helpers() -> None:
    assert sqlite_path("sqlite+aiosqlite:///var/x.db") == Path("var/x.db")
    assert sqlite_path("sqlite+aiosqlite:///:memory:") is None
    assert sqlite_path("postgresql+asyncpg://h/db") is None
    assert sync_url("postgresql+asyncpg://h/db") == "postgresql://h/db"


def _request_row(i: int) -> dict[str, object]:
    return {
        "id": f"r{i}",
        "received_at": "2026-01-01T00:00:00.000Z",
        "app": "a",
        "key_id": "k",
        "session_id": None,
        "lease_id": None,
        "inbound": "openai_chat",
        "requested_model": "m",
        "stream": 0,
        "task": None,
        "prompt_family": None,
        "sensitivity": "internal",
        "policy_name": None,
        "policy_version": None,
        "router_version": None,
        "catalog_version": "v",
        "config_hash": "h",
        "cache_result": "miss",
        "final_model": "m",
        "status": "ok",
        "error_code": None,
        "http_status": 200,
        "input_tokens": 1,
        "cached_input_tokens": 0,
        "cache_write_tokens": 0,
        "output_tokens": 1,
        "reasoning_tokens": 0,
        "usage_estimated": 0,
        "ttft_ms": 1,
        "total_ms": 2,
        "overhead_us": 3,
        "tags_json": None,
    }


async def test_writer_batches_in_foreign_key_order_and_drops_payloads(tmp_path: Path) -> None:
    url = f"sqlite+aiosqlite:///{tmp_path}/w.db"
    migrate(url)
    engine = make_engine(url)
    metrics = Metrics()
    writer = LedgerWriter(
        engine, metrics=metrics, flush_interval_s=0.01, drop_payloads_over=3, shed_over=5
    )
    writer.submit(
        "payloads",
        {
            "request_id": "r0",
            "created_at": "t",
            "request_zst": b"x",
            "response_zst": None,
            "redacted": 0,
        },
    )
    writer.submit("requests", _request_row(0))
    with pytest.raises(KeyError):
        writer.submit("nope", {})
    assert await writer.flush() == 2
    for i in range(1, 5):
        writer.submit("requests", _request_row(i))
    writer.submit(
        "payloads",
        {
            "request_id": "r1",
            "created_at": "t",
            "request_zst": b"x",
            "response_zst": None,
            "redacted": 0,
        },
    )
    assert writer.dropped == 1
    writer.submit("requests", _request_row(5))
    writer.submit("requests", _request_row(6))
    assert writer.saturated
    await writer.start()
    await writer.stop()
    assert writer.backlog == 0
    async with engine.connect() as conn:
        ids = sorted(r[0] for r in (await conn.execute(select(requests.c.id))).all())
    assert ids == [f"r{i}" for i in range(7)]
    assert b"switchyard_ledger_dropped_rows_total" in metrics.render()
    await engine.dispose()


async def test_a_drained_writer_has_stored_every_row_submitted_before(tmp_path: Path) -> None:
    """A label is counted from the ledger's rows, so the writer has to finish what it holds first,
    also when that is more than one flush takes or when another flush took it."""
    url = f"sqlite+aiosqlite:///{tmp_path}/drain.db"
    migrate(url)
    engine = make_engine(url)
    writer = LedgerWriter(engine, batch_rows=1)

    async def stored() -> int:
        async with engine.connect() as conn:
            return (await conn.execute(select(func.count()).select_from(requests))).scalar_one()

    for i in range(50):
        writer.submit("requests", _request_row(i))
    await writer.drain()
    assert await stored() == 50
    writer.submit("requests", _request_row(50))
    under_way = asyncio.create_task(writer.flush())
    await asyncio.sleep(0)
    assert writer.backlog == 0
    await writer.drain()
    assert await stored() == 51
    assert await under_way == 1
    await engine.dispose()


async def test_writer_requeues_a_failed_batch(tmp_path: Path) -> None:
    url = f"sqlite+aiosqlite:///{tmp_path}/f.db"
    migrate(url)
    engine = make_engine(url)
    writer = LedgerWriter(engine)
    writer.submit(
        "attempts",
        {
            "request_id": "missing",
            "n": 1,
            "step": 0,
            "backend_id": "b",
            "model": "m",
            "started_at": "t",
            "ttft_ms": None,
            "total_ms": None,
            "status": "ok",
            "error_class": None,
            "input_tokens": None,
            "cached_input_tokens": None,
            "cache_write_tokens": None,
            "output_tokens": None,
            "reasoning_tokens": None,
            "provider_request_id": None,
        },
    )
    with pytest.raises(Exception, match="FOREIGN KEY"):
        await writer.flush()
    assert writer.backlog == 1
    await engine.dispose()


def test_logging_redacts_and_metrics_render(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging("info", str(tmp_path / "logs" / "s.log"))
    get_logger(component="t").info(
        "test.event",
        api_key="should-not-appear",  # pragma: allowlist secret
        note="key sk-ant-" + "q" * 20,  # pragma: allowlist secret
    )
    line = capsys.readouterr().out.strip().splitlines()[-1]
    event = json.loads(line)
    assert event["api_key"] == "[redacted]"
    assert "q" * 20 not in event["note"]
    assert (tmp_path / "logs" / "s.log").read_text().strip()
    assert redact_processor(None, "info", {"token": "x"}) == {"token": "[redacted]"}
    metrics = Metrics()
    assert (
        "switchyard_requests_total" in metrics.names() or "switchyard_requests" in metrics.names()
    )
    configure_logging("warning", None)


async def test_a_connection_opens_while_another_one_writes(tmp_path: Path) -> None:
    """Regression: the database stayed in rollback-journal mode after migrating, and each
    new connection tried to switch it to WAL, which fails at once while another connection
    is writing, so a flush that opened a connection at the wrong moment raised
    'database is locked'."""
    import sqlite3

    from sqlalchemy import text

    path = tmp_path / "busy.db"
    url = f"sqlite+aiosqlite:///{path}"
    migrate(url)
    writer = sqlite3.connect(path, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    writer.execute("CREATE TABLE scratch (x INTEGER)")
    engine = make_engine(url)
    try:
        async with engine.connect() as conn:
            assert (await conn.execute(text("SELECT count(*) FROM requests"))).scalar() == 0
    finally:
        writer.execute("ROLLBACK")
        writer.close()
        await engine.dispose()
    assert sqlite3.connect(path).execute("PRAGMA journal_mode").fetchone() == ("wal",)


async def test_stopping_finishes_a_flush_under_way_instead_of_losing_its_batch(
    tmp_path: Path,
) -> None:
    # Regression: stop() cancelled the writer's task, and a cancel inside a flush's
    # transaction rolled back a batch that had already left the queue.
    import asyncio
    from collections.abc import AsyncIterator
    from contextlib import asynccontextmanager
    from typing import Any

    url = f"sqlite+aiosqlite:///{tmp_path}/ledger.db"
    migrate(url)
    engine = make_engine(url)
    started = asyncio.Event()

    class SlowConnection:
        def __init__(self, conn: Any) -> None:
            self.conn = conn

        async def execute(self, *args: Any, **kwargs: Any) -> Any:
            started.set()
            await asyncio.sleep(0.2)
            return await self.conn.execute(*args, **kwargs)

    class SlowEngine:
        @asynccontextmanager
        async def begin(self) -> AsyncIterator[SlowConnection]:
            async with engine.begin() as conn:
                yield SlowConnection(conn)

    writer = LedgerWriter(SlowEngine(), flush_interval_s=0.01)  # type: ignore[arg-type]
    for i in range(10):
        writer.submit(
            "feedback",
            {"request_id": f"r{i}", "source": "user", "label": "accept", "created_at": "now"},
        )
    await writer.start()
    await asyncio.wait_for(started.wait(), timeout=5)
    await writer.stop()
    async with engine.connect() as conn:
        count = (await conn.execute(select(func.count()).select_from(feedback))).scalar()
    await engine.dispose()
    assert count == 10
