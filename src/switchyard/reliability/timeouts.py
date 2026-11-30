"""Deadlines and per-attempt timeouts (design section 12.1).

The whole request runs under one deadline, three times its latency target
and at most 600 seconds. Requests pinned to a model, and requests with
reasoning on, take the 600-second attempt limit instead unless they set a
latency target themselves, because a drop-in client expects the model it
asked for to finish. Each attempt then gets what is left of the deadline.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import TypeVar

from switchyard.core.errors import TimeoutPhase, UpstreamTimeout

T = TypeVar("T")
MAX_DEADLINE_S = 600.0


def request_deadline_s(
    *,
    request_slo_ms: int | None,
    app_slo_ms: int,
    pinned: bool,
    reasoning: bool,
    attempt_s: float = MAX_DEADLINE_S,
) -> float:
    if request_slo_ms is not None:
        return min(MAX_DEADLINE_S, 3 * request_slo_ms / 1000.0)
    if pinned or reasoning:
        return min(MAX_DEADLINE_S, attempt_s)
    return min(MAX_DEADLINE_S, 3 * app_slo_ms / 1000.0)


async def next_within[T](
    agen: AsyncIterator[T], timeout_s: float, *, phase: TimeoutPhase, backend_id: str
) -> T:
    """Wait for the next item of a stream, turning a quiet gap into a typed timeout."""
    try:
        async with asyncio.timeout(max(timeout_s, 0.0)):
            return await anext(agen)
    except TimeoutError as exc:
        raise UpstreamTimeout(
            f"no {phase} event within {timeout_s:.1f} s", phase=phase, backend_id=backend_id
        ) from exc
