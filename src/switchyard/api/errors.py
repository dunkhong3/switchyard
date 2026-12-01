"""Turning typed gateway errors into HTTP responses, in the OpenAI or the Anthropic shape (design section 5.6).

OpenAI routes answer with `{"error": {...}}` and Anthropic routes with
`{"type": "error", "error": {...}, "request_id": ...}`, as each provider
does, so each SDK raises its usual exception class. Both add a `switchyard`
object with details such as an approval ID or the reason each model was
ruled out, and 429 and 503 answers carry `Retry-After`.
"""

from __future__ import annotations

import math
from typing import Any

from fastapi.responses import JSONResponse

from switchyard.core.errors import GatewayError

ANTHROPIC_PREFIXES = ("/v1/messages",)


def is_anthropic_path(path: str) -> bool:
    return path.startswith(ANTHROPIC_PREFIXES)


def error_response(exc: GatewayError, *, path: str, request_id: str | None = None) -> JSONResponse:
    # A routing trace stays in the ledger for `switchyard explain` and is too
    # large for an error body, so it is left out here.
    details: dict[str, Any] = {k: v for k, v in exc.details.items() if k != "trace"}
    if request_id:
        details["request_id"] = request_id
    headers: dict[str, str] = {}
    if exc.retry_after_s is not None:
        headers["retry-after"] = str(max(1, math.ceil(exc.retry_after_s)))
        details["retry_after_s"] = exc.retry_after_s
    if request_id:
        headers["x-switchyard-request-id"] = request_id
    if is_anthropic_path(path):
        body: dict[str, Any] = {
            "type": "error",
            "error": {"type": exc.anthropic_type, "message": exc.message},
            "request_id": request_id,
            "switchyard": details,
        }
        return JSONResponse(body, status_code=exc.anthropic_status or exc.status, headers=headers)
    body = {
        "error": {
            "message": exc.message,
            "type": exc.anthropic_type,
            "param": exc.param,
            "code": exc.code,
        },
        "switchyard": details,
    }
    return JSONResponse(body, status_code=exc.status, headers=headers)
