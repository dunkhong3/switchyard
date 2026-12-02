"""The OpenAI Chat Completions route, streaming and not (design section 5.1)."""

from __future__ import annotations

import time
from typing import Any, cast

import orjson
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from switchyard.api.auth import authenticate
from switchyard.api.controls import merge_header_controls
from switchyard.api.state import AppState
from switchyard.api.streaming import sse_response
from switchyard.core.errors import InvalidRequestError, RequestTooLarge
from switchyard.execution import pipeline
from switchyard.providers.translate.openai_chat import parse_request
from switchyard.providers.translate.openai_response import OpenAIStreamEncoder, render_response
from switchyard.telemetry.tracing import trace_headers

router = APIRouter()


async def read_json(request: Request, max_mb: float) -> dict[str, Any]:
    raw = await request.body()
    if len(raw) > max_mb * 1024 * 1024:
        raise RequestTooLarge(f"body is over {max_mb:g} MB")
    try:
        body = orjson.loads(raw)
    except orjson.JSONDecodeError as exc:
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
        body, headers = await pipeline.dry_run(gw, req, principal)
        return JSONResponse(body, headers=headers)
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
