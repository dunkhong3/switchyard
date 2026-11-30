"""Hedged requests, which race a second candidate when the first is slow (design section 12.6).

If the primary has not produced its first token, or for a buffered request
its whole answer, after `after_s`, the second-best candidate starts too. The
first to succeed wins and the other is cancelled, and a loser that finished
at the same moment is handed to `discard`, so an open stream is closed
rather than leaked. Hedging is off unless an app turns it on.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")


async def hedged[T](
    primary: Callable[[], Awaitable[T]],
    secondary: Callable[[], Awaitable[T]] | None,
    after_s: float,
    discard: Callable[[T], Awaitable[None]] | None = None,
) -> tuple[T, int]:
    """Return the first successful result and 0 for the primary or 1 for the secondary."""
    first = asyncio.ensure_future(primary())
    done, _ = await asyncio.wait({first}, timeout=max(after_s, 0.0))
    if done or secondary is None:
        return await first, 0
    second = asyncio.ensure_future(secondary())
    index: dict[asyncio.Future[T], int] = {first: 0, second: 1}
    pending: set[asyncio.Future[T]] = {first, second}
    errors: list[BaseException] = []
    try:
        while pending:
            finished, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            winners = [f for f in finished if not f.cancelled() and f.exception() is None]
            errors.extend(
                e for f in finished if not f.cancelled() and (e := f.exception()) is not None
            )
            if winners:
                winner = min(winners, key=lambda f: index[f])
                for extra in winners:
                    if extra is not winner and discard is not None:
                        await discard(extra.result())
                return winner.result(), index[winner]
        raise errors[0]
    finally:
        for task in pending:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                result = await task
                if discard is not None:
                    await discard(result)
