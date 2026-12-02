"""The Anthropic Messages route and its token-count companion (design section 5.1)."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from switchyard.api.auth import authenticate
from switchyard.api.controls import merge_header_controls
from switchyard.api.openai_routes import read_json
from switchyard.api.state import AppState
from switchyard.api.streaming import sse_response
from switchyard.execution import pipeline
from switchyard.providers.translate.anthropic_messages import parse_request
from switchyard.providers.translate.anthropic_response import (
    AnthropicStreamEncoder,
    render_response,
)
from switchyard.telemetry.tracing import trace_headers

router = APIRouter()


@router.post("/v1/messages", response_model=None)
async def messages(request: Request) -> Response:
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
    response_id = f"msg_{request_id}"
    if req.controls.dry_run:
        body, headers = await pipeline.dry_run(gw, req, principal)
        return JSONResponse(body, headers=headers)
    if req.stream:
        handle = await pipeline.stream(gw, req, principal)
        encoder = AnthropicStreamEncoder(
            response_id=response_id,
            model=handle.model,
            input_estimate=gw.tokens.estimate(handle.model, req),
            origin_provider=handle.origin_provider,
        )
        return sse_response(
            handle.events, encoder.encode, epilogue=encoder.end, headers=handle.headers
        )
    result = await pipeline.complete(gw, req, principal)
    rendered = render_response(result.response, response_id=response_id)
    if result.switchyard is not None:
        rendered["switchyard"] = result.switchyard
    return JSONResponse(rendered, headers=result.headers)


@router.post("/v1/messages/count_tokens")
async def count_tokens(request: Request) -> dict[str, int]:
    """Estimate input tokens the way design section 9.1 describes for Anthropic-style counts."""
    state: AppState = request.app.state.sy
    gw = state.gateway
    principal = await authenticate(request, gw.config, state.keys)
    body = await read_json(request, gw.config.reliability.limits.max_body_mb)
    body.setdefault("max_tokens", 1)
    req = parse_request(
        body,
        request_id=gw.ids.new(),
        received_at=gw.clock.now(),
        app=principal.app,
        key_id=principal.key_id,
    )
    return {"input_tokens": gw.tokens.estimate(req.requested_model, req)}
