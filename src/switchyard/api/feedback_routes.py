"""`POST /v1/feedback`, which labels an answer (design section 5.8).

A key may label only the requests it made, unless it has the admin scope,
and any other request ID gets a 404, so one app cannot learn whether another
app's request exists. Sending the same request and source again replaces
the earlier label.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from switchyard.api.auth import authenticate
from switchyard.api.state import AppState
from switchyard.core.errors import NotFound
from switchyard.execution.feedback import record
from switchyard.execution.lookup import request_summary

router = APIRouter()


class FeedbackBody(BaseModel):
    request_id: str = Field(min_length=1, max_length=64)
    label: Literal["accept", "reject", "partial"]
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    source: Literal["user", "app", "verifier", "judge"] = "user"
    reason: str | None = Field(default=None, max_length=64, pattern=r"^[a-z0-9_.\-]+$")
    comment: str | None = Field(default=None, max_length=2000)


@router.post("/v1/feedback")
async def give_feedback(body: FeedbackBody, request: Request) -> dict[str, Any]:
    state: AppState = request.app.state.sy
    gw = state.gateway
    principal = await authenticate(request, gw.config, state.keys, scope="feedback")
    found = await request_summary(gw, body.request_id)
    owner = found is not None and (
        found["key_id"] == principal.key_id or "admin" in principal.scopes
    )
    if not owner:
        raise NotFound(f"no request {body.request_id} for this key", param="request_id")
    row = await record(
        gw,
        request_id=body.request_id,
        source=body.source,
        label=body.label,
        score=body.score,
        reason=body.reason,
        comment=body.comment,
        key_id=principal.key_id,
    )
    return {"object": "switchyard.feedback", **row}
