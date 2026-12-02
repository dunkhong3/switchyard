"""The governance store across threads (regression for a crash in CI on 2026-12-02)."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from pathlib import Path

from support.gateway import gateway_harness
from switchyard.governance.store import GovernanceStore


def test_closing_the_store_waits_for_a_query_in_another_thread(tmp_path: Path) -> None:
    store = GovernanceStore(tmp_path / "governance.db")
    store.conn.create_function("slow", 0, lambda: time.sleep(0.3) or 1)
    finished: list[float] = []
    results: list[object] = []

    def ask() -> None:
        results.append([tuple(r) for r in store.query("SELECT slow()")])
        finished.append(time.monotonic())

    worker = threading.Thread(target=ask)
    worker.start()
    time.sleep(0.05)
    store.close()
    closed = time.monotonic()
    worker.join()
    # Without the lock, close ran while SQLite was still inside the query.
    assert results == [[(1,)]]
    assert finished[0] <= closed


async def test_the_daily_anchor_stays_on_the_event_loops_thread(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        gov = h.gateway.governance
        seen: list[int] = []
        original = gov.anchor_if_due

        def spy(path: Path) -> bool:
            seen.append(threading.get_ident())
            return original(path)

        gov.anchor_if_due = spy  # type: ignore[method-assign]
        task = asyncio.create_task(gov.anchor_daily(tmp_path / "anchor.txt"))
        for _ in range(200):
            if seen:
                break
            await asyncio.sleep(0.01)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        # The gateway's own anchor task runs the spy too, and a worker thread
        # could not be stopped when the gateway stopped.
        assert seen
        assert set(seen) == {threading.get_ident()}
