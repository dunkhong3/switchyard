"""Canonical requests built in code for unit tests."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from switchyard.core.types import (
    CanonicalRequest,
    Message,
    RoutingControls,
    SystemBlock,
    TextPart,
)


def request(
    *messages: Message,
    system: str | None = None,
    tags: dict[str, str] | None = None,
    **extra: Any,
) -> CanonicalRequest:
    if tags:
        extra["controls"] = RoutingControls(tags=tags)
    return CanonicalRequest(
        request_id="req-1",
        received_at=datetime(2026, 11, 30, tzinfo=UTC),
        app="default",
        key_id="none",
        inbound="openai_chat",
        requested_model="fake/small",
        system=[SystemBlock(parts=[TextPart(text=system)])] if system else [],
        messages=list(messages) or [user("hello there")],
        **extra,
    )


def user(text: str) -> Message:
    return Message(role="user", parts=[TextPart(text=text)])
