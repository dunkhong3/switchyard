"""The native Anthropic adapter against hand-written fixtures, mocked with respx."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime

import httpx
import pytest
import respx

from support.fixtures import fixture, response_for
from switchyard.core.clock import Deadline, SystemClock
from switchyard.core.errors import (
    AuthFailed,
    ContextLengthExceeded,
    Overloaded,
    RateLimited,
    StreamInterrupted,
    UpstreamServerError,
)
from switchyard.core.types import (
    CanonicalRequest,
    Finish,
    GenerationParams,
    Message,
    ModelCapabilities,
    ReasoningConfig,
    ReasoningDelta,
    ResponseFormat,
    StreamStart,
    TextDelta,
    TextPart,
    ToolCallDelta,
    ToolChoice,
    ToolSpec,
    UsageEvent,
)
from switchyard.providers.anthropic import API_VERSION, AnthropicAdapter
from switchyard.providers.base import CachePlan, ProviderRequest

TEST_KEY = "test-key-not-real"  # pragma: allowlist secret
BASE = "https://api.anthropic.test"
CAPS = ModelCapabilities(
    reasoning="effort", structured_output="native", forced_tool_choice=False, tools="parallel"
)


def preq(**kw: object) -> ProviderRequest:
    req = CanonicalRequest(
        request_id="r",
        received_at=datetime(2026, 1, 1, tzinfo=UTC),
        app="a",
        key_id="k",
        inbound="openai_chat",
        requested_model="anthropic/claude-sonnet-5-5",
        messages=[Message(role="user", parts=[TextPart(text="hi")])],
        **kw,  # type: ignore[arg-type]
    )
    return ProviderRequest(
        request=req,
        catalog_model="anthropic/claude-sonnet-5-5",
        upstream_model="claude-sonnet-5-5",
        max_output_tokens=1000,
    )


def adapter() -> AnthropicAdapter:
    return AnthropicAdapter(
        "anthropic",
        base_url=BASE,
        api_key=TEST_KEY,
        capabilities={"anthropic/claude-sonnet-5-5": CAPS},
        beta_headers={"anthropic/claude-sonnet-5-5": ["example-beta-2026-01-01"]},
    )  # pragma: allowlist secret


def deadline() -> Deadline:
    return Deadline.after(SystemClock(), 30)


@respx.mock
async def test_text_response_and_the_request_we_send() -> None:
    route = respx.post(f"{BASE}/v1/messages").mock(
        return_value=response_for(fixture("anthropic", "text"))
    )
    request = preq(
        params=GenerationParams(
            temperature=0.1,
            tool_choice=ToolChoice(mode="required"),
            reasoning=ReasoningConfig(effort="low"),
            response_format=ResponseFormat(type="json_schema", schema={"type": "object"}),
        ),
        tools=[ToolSpec(name="f")],
    )
    resp = await adapter().complete(request, deadline())
    assert resp.message.text() == "Hello! How can I help you today?"
    assert resp.usage.input_tokens == 12
    sent = route.calls.last.request
    assert sent.headers["anthropic-version"] == API_VERSION
    assert sent.headers["x-api-key"] == TEST_KEY
    assert sent.headers["anthropic-beta"] == "example-beta-2026-01-01"
    body = json.loads(sent.content)
    assert body["model"] == "claude-sonnet-5-5"
    assert body["max_tokens"] == 1000
    assert "temperature" not in body
    assert body["tool_choice"] == {"type": "auto"}
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {
        # Claude requires every object closed, so the translation closes it.
        "format": {
            "type": "json_schema",
            "schema": {"type": "object", "additionalProperties": False},
        },
        "effort": "low",
    }


@respx.mock
async def test_tool_use_and_cache_usage() -> None:
    respx.post(f"{BASE}/v1/messages").mock(
        side_effect=[
            response_for(fixture("anthropic", "tool_use")),
            response_for(fixture("anthropic", "thinking_cache")),
        ]
    )
    tool = await adapter().complete(preq(), deadline())
    assert tool.finish_reason == "tool_calls"
    assert json.loads(tool.message.tool_calls[0].arguments) == {"location": "San Francisco, CA"}
    cached = await adapter().complete(preq(), deadline())
    u = cached.usage
    assert (
        u.input_tokens,
        u.cached_input_tokens,
        u.cache_write_tokens,
        u.cache_write_1h_tokens,
        u.reasoning_tokens,
    ) == (10520, 9000, 1500, 1000, 280)


@respx.mock
async def test_automatic_cache_plan_sets_top_level_cache_control() -> None:
    route = respx.post(f"{BASE}/v1/messages").mock(
        return_value=response_for(fixture("anthropic", "text"))
    )
    request = preq()
    planned = ProviderRequest(
        request=request.request,
        catalog_model=request.catalog_model,
        upstream_model=request.upstream_model,
        max_output_tokens=10,
        cache_plan=CachePlan(automatic=True, ttl="1h"),
    )
    await adapter().complete(planned, deadline())
    assert json.loads(route.calls.last.request.content)["cache_control"] == {
        "type": "ephemeral",
        "ttl": "1h",
    }


@respx.mock
async def test_the_losses_of_translation_come_back_with_the_answer() -> None:
    # Regression: the adapter read its translation's losses only to unwrap emulated JSON
    # and then dropped them, so the ledger never showed one, such as a dropped temperature.
    respx.post(f"{BASE}/v1/messages").mock(
        side_effect=[
            response_for(fixture("anthropic", "text")),
            response_for(fixture("anthropic", "stream_text")),
            response_for(fixture("anthropic", "text")),
        ]
    )
    params = GenerationParams(temperature=0.1)
    resp = await adapter().complete(preq(params=params), deadline())
    assert resp.transforms == ["dropped_sampling_params"]
    events = [e async for e in adapter().stream(preq(params=params, stream=True), deadline())]
    assert isinstance(events[0], StreamStart)
    assert events[0].transforms == ("dropped_sampling_params",)
    assert (await adapter().complete(preq(), deadline())).transforms == []


@respx.mock
async def test_streams_parse_into_canonical_events() -> None:
    respx.post(f"{BASE}/v1/messages").mock(
        side_effect=[
            response_for(fixture("anthropic", "stream_text")),
            response_for(fixture("anthropic", "stream_tool_use")),
        ]
    )
    events = [e async for e in adapter().stream(preq(stream=True), deadline())]
    assert isinstance(events[0], StreamStart)
    assert "".join(e.text for e in events if isinstance(e, TextDelta)) == "Hello!"
    usage = next(e for e in events if isinstance(e, UsageEvent))
    assert (usage.usage.input_tokens, usage.usage.output_tokens) == (25, 15)
    tool_events = [e async for e in adapter().stream(preq(stream=True), deadline())]
    args = "".join(e.arguments for e in tool_events if isinstance(e, ToolCallDelta))
    assert json.loads(args) == {"location": "San Francisco, CA"}
    assert [e.finish_reason for e in tool_events if isinstance(e, Finish)] == ["tool_calls"]
    assert not any(isinstance(e, ReasoningDelta) for e in tool_events)


@respx.mock
async def test_stream_error_events_and_cut_streams() -> None:
    respx.post(f"{BASE}/v1/messages").mock(
        side_effect=[
            response_for(fixture("anthropic", "stream_error_overloaded")),
            httpx.Response(
                200,
                content=b'event: message_start\ndata: {"type":"message_start","message":{"id":"m","usage":{"input_tokens":1,"output_tokens":1}}}\n\n',
                headers={"content-type": "text/event-stream"},
            ),
        ]
    )
    with pytest.raises(Overloaded):
        _ = [e async for e in adapter().stream(preq(stream=True), deadline())]
    with pytest.raises(StreamInterrupted):
        _ = [e async for e in adapter().stream(preq(stream=True), deadline())]


@pytest.mark.parametrize(
    ("name", "error"),
    [
        ("error_rate_limit", RateLimited),
        ("error_spend_cap", AuthFailed),
        ("error_overloaded", Overloaded),
        ("error_prompt_too_long", ContextLengthExceeded),
        ("error_auth", AuthFailed),
    ],
)
@respx.mock
async def test_error_fixtures_map_to_typed_errors(name: str, error: type[Exception]) -> None:
    respx.post(f"{BASE}/v1/messages").mock(return_value=response_for(fixture("anthropic", name)))
    with pytest.raises(error) as info:
        await adapter().complete(preq(), deadline())
    if isinstance(info.value, RateLimited):
        assert info.value.retry_after_s == 20.0
    respx.post(f"{BASE}/v1/messages").mock(return_value=response_for(fixture("anthropic", name)))
    with pytest.raises(error):
        _ = [e async for e in adapter().stream(preq(stream=True), deadline())]


@respx.mock
async def test_count_tokens_health_and_transport_errors() -> None:
    respx.post(f"{BASE}/v1/messages/count_tokens").mock(
        side_effect=[
            httpx.Response(200, json={"input_tokens": 17}),
            httpx.Response(500, json={}),
            httpx.ConnectError("down"),
        ]
    )
    respx.get(f"{BASE}/v1/models").mock(
        side_effect=[httpx.Response(200, json={"data": []}), httpx.ConnectError("down")]
    )
    a = adapter()
    assert await a.count_tokens(preq()) == 17
    assert await a.count_tokens(preq()) is None
    assert await a.count_tokens(preq()) is None
    assert (await a.health()).ok
    assert not (await a.health()).ok
    assert a.capabilities("anthropic/claude-sonnet-5-5").reasoning == "effort"
    respx.post(f"{BASE}/v1/messages").mock(
        side_effect=[
            httpx.ConnectTimeout("slow"),
            httpx.ReadTimeout("slow"),
            httpx.ConnectError("x"),
            httpx.Response(200, content=b"not json"),
        ]
    )
    from switchyard.core.errors import UpstreamServerError, UpstreamTimeout

    for expected in (UpstreamTimeout, UpstreamTimeout, UpstreamServerError, UpstreamServerError):
        with pytest.raises(expected):
            await a.complete(preq(), deadline())
    respx.post(f"{BASE}/v1/messages").mock(side_effect=httpx.RemoteProtocolError("cut"))
    with pytest.raises(StreamInterrupted):
        _ = [e async for e in a.stream(preq(stream=True), deadline())]
    await a.aclose()


@respx.mock
async def test_the_list_of_models_is_read_page_by_page_with_the_day_of_each_release() -> None:
    def page(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("after_id") is None:
            first = {"id": "claude-opus-5-6", "created_at": "2026-12-21T00:00:00Z"}
            return httpx.Response(
                200, json={"data": [first], "has_more": True, "last_id": "claude-opus-5-6"}
            )
        assert request.url.params["after_id"] == "claude-opus-5-6"
        # A release day that Anthropic does not know is given as the start of 1970.
        last = {"id": "claude-example", "created_at": "1970-01-01T00:00:00Z"}
        return httpx.Response(
            200, json={"data": [last], "has_more": False, "last_id": "claude-example"}
        )

    route = respx.get(f"{BASE}/v1/models").mock(side_effect=page)
    listing = adapter()
    assert await listing.models() == {"claude-opus-5-6": date(2026, 12, 21), "claude-example": None}
    assert route.call_count == 2
    assert route.calls[0].request.headers["x-api-key"] == TEST_KEY
    await listing.aclose()


@respx.mock
async def test_a_list_that_cannot_be_read_raises_one_of_our_own_errors() -> None:
    route = respx.get(f"{BASE}/v1/models")
    listing = adapter()
    for answer, error in (
        (httpx.Response(401, json={"error": {"message": "no such key"}}), AuthFailed),
        (httpx.Response(200, json={"models": []}), UpstreamServerError),
        (httpx.Response(200, text="not json"), UpstreamServerError),
        (httpx.ConnectError("no route"), UpstreamServerError),
    ):
        route.mock(**{"side_effect" if isinstance(answer, Exception) else "return_value": answer})
        with pytest.raises(error):
            await listing.models()
    await listing.aclose()
