"""Several answers to one request, which is what `n` above 1 asks for (design section 5.1).

Only local servers return several answers from one call, so the gateway asks
for each answer as a request of its own and the route merges them into one
response. The first answer goes through the router as usual, and the others
are pinned to the model that served it, so every answer comes from the same
model, while a request that names a model runs all of its answers at once.
Each extra answer is a request in the ledger, tagged with the request it
belongs to, and the loop guard and the watch for repeated requests skip it,
because it repeats the first request on purpose. A seed moves on by one for
each extra answer, so the answers differ and a repeat of the whole request
still gets the same ones, from the exact cache when the model ignores seeds.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable

from switchyard.core.errors import InvalidRequestError
from switchyard.core.types import CanonicalRequest, Usage
from switchyard.execution import pipeline
from switchyard.execution.gateway import Gateway, Principal
from switchyard.execution.pipeline import Result, StreamHandle


def single(req: CanonicalRequest) -> CanonicalRequest:
    """The request asking for one answer, which is the first of its samples."""
    return req.model_copy(update={"params": req.params.model_copy(update={"n": 1})})


def extra(gw: Gateway, req: CanonicalRequest, model: str, count: int) -> list[CanonicalRequest]:
    """The requests for answers 2 to `count`, pinned to `model`, each with its own ID."""
    out: list[CanonicalRequest] = []
    for i in range(1, count):
        seed = req.params.seed + i if req.params.seed is not None else None
        tags = {**req.controls.tags, "sample_of": req.request_id, "sample": str(i)}
        out.append(
            req.model_copy(
                update={
                    "request_id": gw.ids.new(),
                    "requested_model": model,
                    "params": req.params.model_copy(update={"n": 1, "seed": seed}),
                    "controls": req.controls.model_copy(update={"tags": tags}),
                    "sample_of": req.request_id,
                }
            )
        )
    return out


def checked(gw: Gateway, req: CanonicalRequest) -> int:
    count = req.params.n
    most = gw.config.reliability.limits.max_n
    if not 1 <= count <= most:
        raise InvalidRequestError(f"n must be between 1 and {most}", param="n")
    return count


def total_usage(usages: list[Usage]) -> Usage:
    """What every answer used together, which counts the prompt once for each answer,
    because each answer was a call of its own."""
    return Usage(
        input_tokens=sum(u.input_tokens for u in usages),
        cached_input_tokens=sum(u.cached_input_tokens for u in usages),
        cache_write_tokens=sum(u.cache_write_tokens for u in usages),
        output_tokens=sum(u.output_tokens for u in usages),
        reasoning_tokens=sum(u.reasoning_tokens for u in usages),
        estimated=any(u.estimated for u in usages),
    )


async def _all[T](calls: list[Awaitable[T]], cleanup: Callable[[T], Awaitable[None]]) -> list[T]:
    """Every call's result, or the first error once every call has ended, with the
    results of the others cleaned up, so no answer is left running."""
    results = await asyncio.gather(*calls, return_exceptions=True)
    failed = [r for r in results if isinstance(r, BaseException)]
    if failed:
        for r in results:
            if not isinstance(r, BaseException):
                with contextlib.suppress(Exception):
                    await cleanup(r)
        raise failed[0]
    return [r for r in results if not isinstance(r, BaseException)]


async def _nothing(_: Result) -> None:
    return None


async def _close(handle: StreamHandle) -> None:
    aclose = getattr(handle.events, "aclose", None)
    if aclose is not None:
        await aclose()


async def complete(gw: Gateway, req: CanonicalRequest, principal: Principal) -> list[Result]:
    """Every answer of a request with `n` above 1, the first one first."""
    count = checked(gw, req)
    first = single(req)
    if req.requested_model in gw.catalog:
        calls = [first, *extra(gw, first, req.requested_model, count)]
        return await _all([pipeline.complete(gw, r, principal) for r in calls], _nothing)
    served = await pipeline.complete(gw, first, principal)
    model = served.target.model if served.target is not None else served.response.model
    rest = extra(gw, first, model, count)
    return [served, *await _all([pipeline.complete(gw, r, principal) for r in rest], _nothing)]


async def stream(gw: Gateway, req: CanonicalRequest, principal: Principal) -> list[StreamHandle]:
    """Every answer's stream of a request with `n` above 1, each opened at its first token."""
    count = checked(gw, req)
    first = single(req)
    if req.requested_model in gw.catalog:
        calls = [first, *extra(gw, first, req.requested_model, count)]
        return await _all([pipeline.stream(gw, r, principal) for r in calls], _close)
    opened = await pipeline.stream(gw, first, principal)
    rest = extra(gw, first, opened.model, count)
    try:
        return [opened, *await _all([pipeline.stream(gw, r, principal) for r in rest], _close)]
    except BaseException:
        with contextlib.suppress(Exception):
            await _close(opened)
        raise
