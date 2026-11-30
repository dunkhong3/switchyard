"""`GET /v1/requests/{id}`, which explains one of the calling key's requests (design section 5.1).

Streaming responses cannot carry their cost in a header, because headers go
out before the first byte, so streaming clients read it here instead.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from switchyard.api.auth import authenticate
from switchyard.api.state import AppState
from switchyard.core.errors import NotFound
from switchyard.execution.lookup import request_summary

router = APIRouter()


@router.get("/v1/requests/{request_id}")
async def get_request(request_id: str, request: Request) -> dict[str, Any]:
    state: AppState = request.app.state.sy
    gw = state.gateway
    principal = await authenticate(request, gw.config, state.keys)
    summary = await request_summary(gw, request_id)
    if summary is None or (
        summary["key_id"] != principal.key_id and "admin" not in principal.scopes
    ):
        raise NotFound(f"no request {request_id} for this key")
    return {k: v for k, v in summary.items() if k != "key_id"}
