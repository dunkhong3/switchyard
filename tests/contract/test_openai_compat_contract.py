"""The openai_compat adapter against hand-written OpenAI fixtures, mocked with respx."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
import respx

from support.fixtures import fixture, response_for
from switchyard.core.clock import Deadline, SystemClock
from switchyard.core.errors import AuthFailed, ContextLengthExceeded, RateLimited
from switchyard.core.types import (
    CanonicalRequest,
    Message,
    StreamStart,
    TextDelta,
    TextPart,
    UsageEvent,
)
from switchyard.providers.base import CachePlan, ProviderRequest
from switchyard.providers.openai_compat import OpenAICompatAdapter
from switchyard.providers.profiles import get_profile

BASE = "https://api.openai.test/v1"


def preq(stream: bool = False, cache_key: str | None = None) -> ProviderRequest:
    req = CanonicalRequest(
        request_id="r",
        received_at=datetime(2026, 1, 1, tzinfo=UTC),
        app="a",
        key_id="k",
        inbound="openai_chat",
        requested_model="openai/gpt-example",
        stream=stream,
        messages=[
            Message(
                role="user",
                parts=[TextPart(text="hi", cache_breakpoint=True), TextPart(text="there")],
            )
        ],
    )
    plan = CachePlan(cache_key=cache_key) if cache_key else None
    return ProviderRequest(
        request=req,
        catalog_model="openai/gpt-example",
        upstream_model="gpt-example",
        max_output_tokens=50,
        cache_plan=plan,
    )


def adapter(profile: str = "openai") -> OpenAICompatAdapter:
    return OpenAICompatAdapter(
        "openai", base_url=BASE, profile=get_profile(profile), api_key="test-key-not-real"
    )  # pragma: allowlist secret


def deadline() -> Deadline:
    return Deadline.after(SystemClock(), 30)


@respx.mock
async def test_text_usage_and_the_request_we_send() -> None:
    route = respx.post(f"{BASE}/chat/completions").mock(
        return_value=response_for(fixture("openai", "chat_text"))
    )
    resp = await adapter().complete(preq(cache_key="app:family"), deadline())
    assert resp.message.text() == "Hello there."
    assert (
        resp.usage.input_tokens,
        resp.usage.cached_input_tokens,
        resp.usage.reasoning_tokens,
    ) == (1200, 1024, 32)
    sent = route.calls.last.request
    assert sent.headers["authorization"] == "Bearer test-key-not-real"  # pragma: allowlist secret
    body = json.loads(sent.content)
    assert body["max_completion_tokens"] == 50
    assert body["prompt_cache_key"] == "app:family"
    assert "cache_control" not in json.dumps(body["messages"])


@respx.mock
async def test_openrouter_keeps_cache_markers_and_generic_drops_the_key() -> None:
    route = respx.post(f"{BASE}/chat/completions").mock(
        return_value=response_for(fixture("openai", "chat_text"))
    )
    await adapter("openrouter").complete(preq(cache_key="k"), deadline())
    body = json.loads(route.calls.last.request.content)
    assert "cache_control" in json.dumps(body["messages"])
    assert "prompt_cache_key" not in body


@respx.mock
async def test_parallel_tool_calls_and_streamed_usage() -> None:
    respx.post(f"{BASE}/chat/completions").mock(
        side_effect=[
            response_for(fixture("openai", "chat_tool_calls")),
            response_for(fixture("openai", "stream_text_usage")),
        ]
    )
    resp = await adapter().complete(preq(), deadline())
    assert [c.name for c in resp.message.tool_calls] == ["get_weather", "get_time"]
    events = [e async for e in adapter().stream(preq(stream=True), deadline())]
    assert isinstance(events[0], StreamStart)
    assert "".join(e.text for e in events if isinstance(e, TextDelta)) == "Hi"
    assert isinstance(events[-1], UsageEvent)


@pytest.mark.parametrize(
    ("name", "error"),
    [
        ("error_rate_limit", RateLimited),
        ("error_quota", AuthFailed),
        ("error_context_length", ContextLengthExceeded),
    ],
)
@respx.mock
async def test_error_fixtures(name: str, error: type[Exception]) -> None:
    respx.post(f"{BASE}/chat/completions").mock(return_value=response_for(fixture("openai", name)))
    with pytest.raises(error) as info:
        await adapter().complete(preq(), deadline())
    if isinstance(info.value, RateLimited):
        assert info.value.retry_after_s == 2.0
