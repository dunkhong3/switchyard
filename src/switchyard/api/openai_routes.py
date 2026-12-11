"""The OpenAI Chat Completions route, streaming and not (design section 5.1).

A request with `n` above 1 gets each answer as a request of its own from the
`samples` module, and this route merges them into one response whose choices
are numbered in order, with their usage added up, and for a stream it
interleaves the answers' chunks as they arrive, each under its own index.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Iterable
from decimal import Decimal
from typing import Any, cast

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from switchyard.api.auth import authenticate
from switchyard.api.controls import merge_header_controls
from switchyard.api.state import AppState
from switchyard.api.streaming import sse_response
from switchyard.core import jsonio
from switchyard.core.errors import InvalidRequestError, RequestTooLarge
from switchyard.core.types import CanonicalRequest, StreamError, StreamEvent, Usage, UsageEvent
from switchyard.cost.money import format_usd, usd_to_nusd
from switchyard.execution import pipeline, samples
from switchyard.providers.translate.openai_chat import parse_request
from switchyard.providers.translate.openai_response import (
    OpenAIStreamEncoder,
    render_response,
    usage_to_openai,
)
from switchyard.telemetry.tracing import trace_headers

router = APIRouter()


async def read_json(request: Request, max_mb: float) -> dict[str, Any]:
    raw = await request.body()
    if len(raw) > max_mb * 1024 * 1024:
        raise RequestTooLarge(f"body is over {max_mb:g} MB")
    try:
        body = jsonio.loads(raw)
    except ValueError as exc:
        raise InvalidRequestError("body is not valid JSON", param="body") from exc
    if not isinstance(body, dict):
        raise InvalidRequestError("body must be a JSON object", param="body")
    return cast(dict[str, Any], body)


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(request: Request) -> Response:
    state: AppState = request.app.state.sy
    gw = state.gateway
    principal = await authenticate(request, gw.config, state.keys)
    body = await read_json(request, gw.config.reliability.limits.max_body_mb)
    request_id = gw.ids.new()
    request.state.request_id = request_id
    req = parse_request(
        body,
        request_id=request_id,
        received_at=gw.clock.now(),
        app=principal.app,
        key_id=principal.key_id,
    )
    req = req.model_copy(
        update={
            "controls": merge_header_controls(req.controls, request.headers),
            "trace_context": trace_headers(request.headers),
        }
    )
    created = int(time.time())
    response_id = f"chatcmpl-{request_id}"
    if req.controls.dry_run:
        # Every answer of `n` goes to the model the first one goes to, so one decision says it.
        body, headers = await pipeline.dry_run(gw, samples.single(req), principal)
        return JSONResponse(body, headers=headers)
    if req.params.n != 1:
        if req.stream:
            handles = await samples.stream(gw, req, principal)
            return merged_stream(handles, req, response_id=response_id, created=created)
        results = await samples.complete(gw, req, principal)
        merged, headers = merged_body(results, response_id=response_id, created=created)
        return JSONResponse(merged, headers=headers)
    if req.stream:
        handle = await pipeline.stream(gw, req, principal)
        encoder = OpenAIStreamEncoder(
            response_id=response_id,
            model=handle.model,
            created=created,
            include_usage=req.stream_include_usage,
        )
        return sse_response(
            handle.events, encoder.encode, epilogue=lambda: [encoder.done()], headers=handle.headers
        )
    result = await pipeline.complete(gw, req, principal)
    rendered = render_response(result.response, response_id=response_id, created=created)
    if result.switchyard is not None:
        rendered["switchyard"] = result.switchyard
    return JSONResponse(rendered, headers=result.headers)


def _sample_headers(first: dict[str, str], each: list[dict[str, str]]) -> dict[str, str]:
    """The first answer's headers, with the cost of every answer and every answer's request ID."""
    headers = dict(first)
    costs = [h.get("x-switchyard-cost-usd") for h in each]
    if all(c is not None for c in costs):
        headers["x-switchyard-cost-usd"] = format_usd(
            sum(usd_to_nusd(Decimal(c)) for c in costs if c is not None)
        )
    headers["x-switchyard-samples"] = ",".join(h.get("x-switchyard-request-id", "") for h in each)
    return headers


def merged_body(
    results: list[pipeline.Result], *, response_id: str, created: int
) -> tuple[dict[str, Any], dict[str, str]]:
    """One response whose choices are the answers in order, with their usage added up."""
    rendered = [
        render_response(r.response, response_id=response_id, created=created) for r in results
    ]
    body = rendered[0]
    body["choices"] = [{**r["choices"][0], "index": i} for i, r in enumerate(rendered)]
    body["usage"] = usage_to_openai(samples.total_usage([r.response.usage for r in results]))
    if results[0].switchyard is not None:
        body["switchyard"] = {
            **results[0].switchyard,
            "samples": [r.switchyard for r in results[1:]],
        }
    return body, _sample_headers(results[0].headers, [r.headers for r in results])


def merged_stream(
    handles: list[pipeline.StreamHandle],
    req: CanonicalRequest,
    *,
    response_id: str,
    created: int,
) -> StreamingResponse:
    """The answers' streams interleaved as their chunks arrive, each under its own index, with
    one usage chunk for them all at the end when the client asked for usage."""
    encoders = [
        OpenAIStreamEncoder(
            response_id=response_id, model=h.model, created=created, include_usage=False, index=i
        )
        for i, h in enumerate(handles)
    ]
    usages: list[Usage] = []

    async def events() -> AsyncIterator[tuple[int, StreamEvent]]:
        queue: asyncio.Queue[tuple[int, StreamEvent | None]] = asyncio.Queue()

        async def pump(i: int, handle: pipeline.StreamHandle) -> None:
            try:
                async for event in handle.events:
                    await queue.put((i, event))
            finally:
                await queue.put((i, None))

        tasks = [asyncio.create_task(pump(i, h)) for i, h in enumerate(handles)]
        try:
            left = len(tasks)
            while left:
                i, event = await queue.get()
                if event is None:
                    left -= 1
                elif isinstance(event, UsageEvent):
                    usages.append(event.usage)
                else:
                    yield i, event
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            for handle in handles:
                aclose = getattr(handle.events, "aclose", None)
                if aclose is not None:
                    with contextlib.suppress(Exception):
                        await aclose()

    def epilogue() -> Iterable[bytes]:
        out: list[bytes] = []
        if req.stream_include_usage and usages:
            total = UsageEvent(usage=samples.total_usage(usages))
            out += OpenAIStreamEncoder(
                response_id=response_id, model=handles[0].model, created=created, include_usage=True
            ).encode(total)[1:]
        out.append(OpenAIStreamEncoder.done())
        return out

    return sse_response(
        events(),
        lambda pair: encoders[pair[0]].encode(pair[1]),
        failed=lambda pair: isinstance(pair[1], StreamError),
        epilogue=epilogue,
        headers=_sample_headers(handles[0].headers, [h.headers for h in handles]),
    )
