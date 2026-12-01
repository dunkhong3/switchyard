"""Running coroutines in virtual time, so load tests on the fake engine are exact and instant."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine, Sequence
from typing import Any

from switchyard.core.clock import ManualClock


async def run_virtual(clock: ManualClock, coros: Sequence[Coroutine[Any, Any, Any]]) -> list[Any]:
    """Run the coroutines together, moving the clock straight to the next sleeper whenever all are blocked."""
    tasks = [asyncio.create_task(c) for c in coros]
    while not all(t.done() for t in tasks):
        for _ in range(20):
            await asyncio.sleep(0)
        if all(t.done() for t in tasks):
            break
        waiters = clock._waiters
        if waiters:
            clock.advance(max(0.0, min(w[0] for w in waiters) - clock.mono))
    return [t.result() for t in tasks]
