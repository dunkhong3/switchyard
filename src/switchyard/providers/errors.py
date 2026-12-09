"""Turning provider HTTP failures into the one upstream error hierarchy (design section 6.5).

Each adapter has one pattern table, because providers hide the same failure
in different places, such as a context-length error inside a 400 message.
The first matching row wins, and every row has a test.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from switchyard.core.errors import (
    AuthFailed,
    ContentFiltered,
    ContextLengthExceeded,
    InvalidUpstreamRequest,
    Overloaded,
    RateLimited,
    UpstreamError,
    UpstreamServerError,
)
from switchyard.core.redact import truncate_upstream_body


@dataclass(frozen=True, slots=True)
class Pattern:
    statuses: tuple[int, ...]
    body: re.Pattern[str] | None
    error: type[UpstreamError]


def _p(statuses: tuple[int, ...], body: str | None, error: type[UpstreamError]) -> Pattern:
    return Pattern(statuses, re.compile(body, re.I) if body else None, error)


OPENAI_PATTERNS: tuple[Pattern, ...] = (
    _p(
        (400, 413, 422),
        r"context[_ ]length|maximum context|too many tokens|prompt is too long|max_tokens .* too large"
        r"|exceeds the available context size|exceed_context_size",
        ContextLengthExceeded,
    ),
    _p((400,), r"content[_ ]filter|content management policy|safety system", ContentFiltered),
    _p((401, 403), None, AuthFailed),
    _p((429,), r"insufficient_quota|exceeded your current quota", AuthFailed),
    _p((429,), None, RateLimited),
    _p((503, 529), None, Overloaded),
    _p((500, 502, 504), None, UpstreamServerError),
    _p((400, 404, 409, 413, 422), None, InvalidUpstreamRequest),
)

ANTHROPIC_PATTERNS: tuple[Pattern, ...] = (
    _p((429,), r"enforced_spend_limit_reached", AuthFailed),
    _p(
        (400, 413),
        r"prompt is too long|context window|too many tokens|exceeds the maximum",
        ContextLengthExceeded,
    ),
    _p((401, 403), None, AuthFailed),
    _p((429,), None, RateLimited),
    _p((529, 503), None, Overloaded),
    _p((500, 502, 504), None, UpstreamServerError),
    _p((400, 404, 409, 413, 422), None, InvalidUpstreamRequest),
)


def retry_after_seconds(headers: Mapping[str, str]) -> float | None:
    value = headers.get("retry-after") or headers.get("Retry-After")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def classify(
    status: int,
    body: str,
    headers: Mapping[str, str],
    *,
    backend_id: str,
    patterns: tuple[Pattern, ...] = OPENAI_PATTERNS,
) -> UpstreamError:
    """Return the typed error for an HTTP failure, with a truncated and redacted message."""
    message = f"upstream {status}: {truncate_upstream_body(body)}"
    for pattern in patterns:
        if status in pattern.statuses and (pattern.body is None or pattern.body.search(body)):
            if pattern.error is RateLimited:
                return RateLimited(
                    message, retry_after_s=retry_after_seconds(headers), backend_id=backend_id
                )
            return pattern.error(message, backend_id=backend_id, status=status)
    if status >= 500:
        return UpstreamServerError(message, backend_id=backend_id, status=status)
    return InvalidUpstreamRequest(message, backend_id=backend_id, status=status)
