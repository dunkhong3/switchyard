"""The batched ledger writer, which keeps database work off the request path (design section 13.1).

Requests hand rows to `submit`, which only appends to a queue, and a
background task inserts them every 250 ms or every 500 rows in one
transaction, in an order that keeps foreign keys valid. Past 50,000 queued
rows, payload rows are dropped first and counted, never request, decision or
attempt rows, and past 200,000 the gateway sheds new requests until the
writer catches up. Budget events never pass through here (ADR 0005).
Stopping lets a flush that is under way finish before the last flush, because
cancelling it inside its transaction would roll back a batch that has already
left the queue, which once lost most of a test's rows on a slow machine.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections import deque
from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine

from switchyard.telemetry.ledger.schema import TABLES, metadata
from switchyard.telemetry.logging import get_logger
from switchyard.telemetry.metrics import Metrics

DROPPABLE = frozenset({"payloads", "request_embeddings"})


class LedgerWriter:
    def __init__(
        self,
        engine: AsyncEngine,
        *,
        metrics: Metrics | None = None,
        flush_interval_s: float = 0.25,
        batch_rows: int = 500,
        drop_payloads_over: int = 50_000,
        shed_over: int = 200_000,
        enabled: bool = True,
    ) -> None:
        self.engine = engine
        self.metrics = metrics
        self.enabled = enabled
        self.flush_interval_s = flush_interval_s
        self.batch_rows = batch_rows
        self.drop_payloads_over = drop_payloads_over
        self.shed_over = shed_over
        self._queue: deque[tuple[str, dict[str, Any]]] = deque()
        self._task: asyncio.Task[None] | None = None
        self._wake = asyncio.Event()
        self._stopping = False
        self._flush_lock = asyncio.Lock()
        self.written = 0
        self.dropped = 0
        self.log = get_logger(component="ledger")

    @property
    def backlog(self) -> int:
        return len(self._queue)

    @property
    def saturated(self) -> bool:
        return len(self._queue) > self.shed_over

    def submit(self, table: str, row: dict[str, Any]) -> None:
        if table not in TABLES:
            raise KeyError(f"unknown ledger table {table}")
        if not self.enabled:
            return
        if table in DROPPABLE and len(self._queue) > self.drop_payloads_over:
            self.dropped += 1
            if self.metrics is not None:
                self.metrics.ledger_dropped_rows_total.labels(table=table).inc()
            return
        self._queue.append((table, row))
        if len(self._queue) >= self.batch_rows:
            self._wake.set()

    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop(), name="ledger-writer")

    async def stop(self) -> None:
        if self._task is not None:
            # The loop ends after any flush under way, which is never cancelled midway.
            self._stopping = True
            self._wake.set()
            await self._task
            self._task = None
        while self._queue:
            await self.flush()

    async def _loop(self) -> None:
        while not self._stopping:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), timeout=self.flush_interval_s)
            self._wake.clear()
            if self._stopping:
                break  # stop() flushes what is left
            try:
                await self.flush()
            except Exception as exc:  # the writer must outlive one bad batch
                self.log.error("ledger.flush_failed", error=str(exc), error_type=type(exc).__name__)
                await asyncio.sleep(self.flush_interval_s)

    async def flush(self) -> int:
        """Insert everything queued so far, grouped by table in foreign-key order."""
        async with self._flush_lock:
            batch: list[tuple[str, dict[str, Any]]] = []
            while self._queue and len(batch) < self.batch_rows * 20:
                batch.append(self._queue.popleft())
            if not batch:
                return 0
            # Rows of one table are inserted together only when they name the
            # same columns, because an executemany needs one shape per call.
            grouped: dict[str, dict[frozenset[str], list[dict[str, Any]]]] = {}
            for table, row in batch:
                grouped.setdefault(table, {}).setdefault(frozenset(row), []).append(row)
            try:
                async with self.engine.begin() as conn:
                    for table in metadata.sorted_tables:
                        for rows in grouped.get(table.name, {}).values():
                            await conn.execute(table.insert(), rows)
            except Exception:
                self._queue.extendleft(reversed(batch))
                raise
            self.written += len(batch)
            return len(batch)

    async def drain(self) -> None:
        """Insert every row submitted so far, those of a flush under way too."""
        left = len(self._queue)
        while True:
            left = min(left - await self.flush(), len(self._queue))
            if left <= 0:
                return
