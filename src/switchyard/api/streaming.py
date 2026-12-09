"""Sending a stream to the client as server-sent events, with keepalives and backpressure (design section 6.7).

A producer task pulls events from the pipeline into a small bounded queue, so
a slow client slows the upstream read rather than letting memory grow, and
the writer sends `: keepalive` after 15 seconds of silence, which keeps
proxies from cutting long reasoning streams. When the client goes away, the
response is cancelled, which cancels the producer and with it the upstream
call, and the pipeline settles the request as cancelled.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable, Iterable

from fastapi.responses import StreamingResponse

from switchyard.core.types import StreamError
from switchyard.providers.sse import KEEPALIVE

_DONE = object()


def _is_error(event: object) -> bool:
    return isinstance(event, StreamError)


def sse_response[E](
    events: AsyncIterator[E],
    encode: Callable[[E], Iterable[bytes]],
    *,
    failed: Callable[[E], bool] = _is_error,
    prologue: Iterable[bytes] = (),
    epilogue: Callable[[], Iterable[bytes]] | None = None,
    headers: dict[str, str] | None = None,
    keepalive_s: float = 15.0,
    queue_size: int = 32,
) -> StreamingResponse:
    async def body() -> AsyncIterator[bytes]:
        queue: asyncio.Queue[object] = asyncio.Queue(maxsize=queue_size)
        errored = False

        async def produce() -> None:
            nonlocal errored
            try:
                async for event in events:
                    if failed(event):
                        errored = True
                    for chunk in encode(event):
                        await queue.put(chunk)
                    if errored:
                        break
            finally:
                await queue.put(_DONE)

        producer = asyncio.create_task(produce())
        try:
            for chunk in prologue:
                yield chunk
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=keepalive_s)
                except TimeoutError:
                    yield KEEPALIVE
                    continue
                if item is _DONE:
                    break
                assert isinstance(item, bytes)
                yield item
            await producer
            if epilogue is not None and not errored:
                for chunk in epilogue():
                    yield chunk
        finally:
            if not producer.done():
                producer.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await producer
            aclose = getattr(events, "aclose", None)
            if aclose is not None:
                with contextlib.suppress(Exception):
                    await aclose()

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={"cache-control": "no-cache", "x-accel-buffering": "no", **(headers or {})},
    )
