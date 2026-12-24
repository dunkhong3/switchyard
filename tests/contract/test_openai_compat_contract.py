"""The openai_compat adapter against hand-written OpenAI fixtures, mocked with respx."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, date, datetime

import httpx
import pytest
import respx

from support.fixtures import fixture, response_for
from switchyard.core.clock import Deadline, SystemClock
from switchyard.core.errors import AuthFailed, ContextLengthExceeded, RateLimited
from switchyard.core.types import (
    CanonicalRequest,
    GenerationParams,
    Message,
    ModelCapabilities,
    ResponseFormat,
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
async def test_a_model_that_refuses_sampling_is_sent_none() -> None:
    # Regression: OpenAI's GPT-6 models accept only their default temperature, so every
    # request that set one, such as an eval at temperature 0, came back as a 400.
    route = respx.post(f"{BASE}/chat/completions").mock(
        return_value=response_for(fixture("openai", "chat_text"))
    )
    base = preq()
    params = GenerationParams(temperature=0.0, top_p=0.5)
    sampled = replace(base, request=base.request.model_copy(update={"params": params}))
    fixed = OpenAICompatAdapter(
        "openai",
        base_url=BASE,
        profile=get_profile("openai"),
        api_key="test-key-not-real",  # pragma: allowlist secret
        capabilities={"openai/gpt-example": ModelCapabilities(sampling=False)},
    )
    await fixed.complete(sampled, deadline())
    body = json.loads(route.calls.last.request.content)
    assert "temperature" not in body
    assert "top_p" not in body
    await adapter().complete(sampled, deadline())
    body = json.loads(route.calls.last.request.content)
    assert (body["temperature"], body["top_p"]) == (0.0, 0.5)


@respx.mock
async def test_the_losses_of_translation_come_back_with_the_answer() -> None:
    # Regression: the adapter dropped the names its translation returned, so neither the
    # ledger nor the transform metric ever showed a loss such as a dropped temperature.
    respx.post(f"{BASE}/chat/completions").mock(
        side_effect=[
            response_for(fixture("openai", "chat_text")),
            response_for(fixture("openai", "stream_text_usage")),
            response_for(fixture("openai", "chat_text")),
        ]
    )
    fixed = OpenAICompatAdapter(
        "openai",
        base_url=BASE,
        profile=get_profile("openai"),
        api_key="test-key-not-real",  # pragma: allowlist secret
        capabilities={"openai/gpt-example": ModelCapabilities(sampling=False)},
    )
    base = preq()
    params = GenerationParams(temperature=0.0)
    sampled = replace(base, request=base.request.model_copy(update={"params": params}))
    resp = await fixed.complete(sampled, deadline())
    assert resp.transforms == ["dropped_sampling_params"]
    streamed = replace(sampled, request=sampled.request.model_copy(update={"stream": True}))
    events = [e async for e in fixed.stream(streamed, deadline())]
    assert isinstance(events[0], StreamStart)
    assert events[0].transforms == ("dropped_sampling_params",)
    assert (await fixed.complete(base, deadline())).transforms == []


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


def test_a_strict_schema_is_closed_and_fully_required_for_openai() -> None:
    # Regression: OpenAI refused every strict schema whose objects were left open, as our
    # synthetic JSON family leaves them, so its models never answered a JSON-schema item.
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "level": {"type": "object", "properties": {"a": {"type": "integer"}}},
        },
        "required": ["name"],
    }
    base = preq()

    def sent(profile: str, strict: bool) -> tuple[dict[str, object], list[str]]:
        fmt = ResponseFormat(type="json_schema", name="nested", schema=schema, strict=strict)
        params = GenerationParams(response_format=fmt)
        asked = replace(base, request=base.request.model_copy(update={"params": params}))
        body, transforms = adapter(profile)._body(asked, stream=False)
        return body["response_format"]["json_schema"]["schema"], transforms

    closed, transforms = sent("openai", strict=True)
    assert closed["additionalProperties"] is False
    assert closed["required"] == ["name", "level"]
    assert closed["properties"]["level"] == {  # type: ignore[index]
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "additionalProperties": False,
        "required": ["a"],
    }
    assert transforms == ["schema_closed", "schema_required_all"]
    # A schema the client did not make strict, or one sent to a local host, goes as written.
    assert sent("openai", strict=False) == (schema, [])
    assert sent("vllm", strict=True) == (schema, [])


@respx.mock
async def test_the_list_of_models_gives_openais_days_and_drops_googles_prefix() -> None:
    models = [
        {"id": "gpt-example", "created": 1_796_515_200, "object": "model", "owned_by": "openai"},
        {"id": "models/gemini-example", "object": "model"},
    ]
    # A page that says there is more but names no last model ends the list, not the program.
    answer = {"object": "list", "data": models, "has_more": True}
    route = respx.get(f"{BASE}/models").mock(return_value=httpx.Response(200, json=answer))
    listing = adapter()
    assert await listing.models() == {"gpt-example": date(2026, 12, 6), "gemini-example": None}
    assert route.call_count == 1
    await listing.aclose()
