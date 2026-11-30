"""Liveness, readiness, metrics and the model list (design section 5.1)."""

from __future__ import annotations

import fnmatch
import hmac
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from switchyard.api.auth import authenticate
from switchyard.api.state import AppState
from switchyard.core.errors import InvalidApiKey

router = APIRouter()


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz", response_model=None)
async def readyz(request: Request) -> Response:
    state: AppState = request.app.state.sy
    ok, detail = await state.gateway.ready()
    return JSONResponse({"ready": ok, "detail": detail}, status_code=200 if ok else 503)


@router.get("/metrics", response_model=None)
async def metrics(request: Request) -> Response:
    state: AppState = request.app.state.sy
    token = state.gateway.config.telemetry.metrics.bearer_token
    if token is not None and token.get_secret_value():
        header = request.headers.get("authorization", "")
        presented = header[7:] if header.lower().startswith("bearer ") else ""
        if not hmac.compare_digest(presented.encode(), token.get_secret_value().encode()):
            raise InvalidApiKey("metrics need the bearer token")
    return Response(state.gateway.metrics.render(), media_type="text/plain; version=0.0.4")


@router.get("/v1/models")
async def models(request: Request) -> dict[str, Any]:
    state: AppState = request.app.state.sy
    gw = state.gateway
    principal = await authenticate(request, gw.config, state.keys)
    app = gw.app_settings(principal.app)
    data: list[dict[str, Any]] = []
    for binding in gw.config.models:
        if not binding.enabled or binding.provider not in gw.adapters:
            continue
        allowed = any(fnmatch.fnmatchcase(binding.id, g) for g in principal.allowed_models) and any(
            fnmatch.fnmatchcase(binding.id, g) for g in app.allowed_models
        )
        if allowed:
            data.append(
                {
                    "id": binding.id,
                    "object": "model",
                    "created": 0,
                    "owned_by": binding.provider,
                    "type": "concrete",
                }
            )
    return {"object": "list", "data": data}
