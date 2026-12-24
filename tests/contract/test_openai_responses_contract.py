"""The adapter for OpenAI's Responses API against fixtures shaped like its real answers, mocked with respx.

The fixtures follow the answers and events the API sent to a probe of
`gpt-6-luna` on 2026-12-09, with their IDs replaced and their usage made
round, which is how the request shapes these tests check were confirmed too.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import respx

from support.fixtures import fixture, response_for
from switchyard.core.clock import Deadline, SystemClock
from switchyard.core.errors import (
    AuthFailed,
    ContextLengthExceeded,
    RateLimited,
    StreamInterrupted,
    UpstreamServerError,
)
from switchyard.core.types import (
    CanonicalRequest,
    Finish,
    GenerationParams,
    ImagePart,
    Message,
    ModelCapabilities,
    ReasoningConfig,
    ReasoningPart,
    ResponseFormat,
    StreamStart,
    SystemBlock,
    TextDelta,
    TextPart,
    ToolCall,
    ToolCallDelta,
    ToolChoice,
    ToolResultPart,
    ToolSpec,
    UsageEvent,
)
from switchyard.cost.catalog import load_catalog
from switchyard.providers.base import CachePlan, ProviderRequest
from switchyard.providers.openai_responses import OpenAIResponsesAdapter
from switchyard.providers.profiles import get_profile

CATALOG = load_catalog(Path(__file__).resolve().parents[2] / "catalog/models.yaml")
BASE = "https://api.openai.test/v1"
MODEL = "openai/gpt-example"
WEATHER = ToolSpec(
    name="get_weather",
    description="The weather in a city.",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}},
)


def preq(
    messages: list[Message] | None = None, limit: int | None = 50, **kw: Any
) -> ProviderRequest:
    plan = kw.pop("cache_plan", None)
    req = CanonicalRequest(
        request_id="r",
        received_at=datetime(2026, 1, 1, tzinfo=UTC),
        app="a",
        key_id="k",
        inbound="openai_chat",
        requested_model=MODEL,
        messages=messages or [Message(role="user", parts=[TextPart(text="hi")])],
        **kw,
    )
    return ProviderRequest(
        request=req,
        catalog_model=MODEL,
        upstream_model="gpt-example",
        max_output_tokens=limit,
        cache_plan=plan,
    )


def adapter(**caps: Any) -> OpenAIResponsesAdapter:
    return OpenAIResponsesAdapter(
        "openai",
        base_url=BASE,
        profile=get_profile("openai"),
        api_key="test-key-not-real",  # pragma: allowlist secret
        capabilities={MODEL: ModelCapabilities(**caps)},
    )


def deadline() -> Deadline:
    return Deadline.after(SystemClock(), 30)


def sent(route: respx.Route) -> dict[str, Any]:
    body: dict[str, Any] = json.loads(route.calls.last.request.content)
    return body


@respx.mock
async def test_text_usage_reasoning_and_the_request_we_send() -> None:
    route = respx.post(f"{BASE}/responses").mock(
        return_value=response_for(fixture("openai_responses", "text"))
    )
    request = preq(
        system=[SystemBlock(parts=[TextPart(text="Be brief.")])],
        messages=[
            Message(
                role="user",
                parts=[
                    TextPart(text="What is this?"),
                    ImagePart(source="base64", media_type="image/png", data="AAAA"),
                ],
            )
        ],
        params=GenerationParams(reasoning=ReasoningConfig(effort="low")),
        cache_plan=CachePlan(cache_key="app:family"),
        user="someone",
    )
    resp = await adapter().complete(request, deadline())
    assert resp.message.text() == "Hello there."
    assert resp.finish_reason == "stop"
    assert (
        resp.usage.input_tokens,
        resp.usage.cached_input_tokens,
        resp.usage.output_tokens,
        resp.usage.reasoning_tokens,
    ) == (1200, 1024, 45, 32)
    assert isinstance(resp.message.parts[0], ReasoningPart)
    assert resp.message.parts[0].text == "A short greeting."
    assert resp.provider_request_id == "resp_text_1"
    assert resp.transforms == []
    assert route.calls.last.request.headers["authorization"] == "Bearer test-key-not-real"
    assert sent(route) == {
        "model": "gpt-example",
        "input": [
            {"role": "system", "content": "Be brief."},
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "What is this?"},
                    {
                        "type": "input_image",
                        "image_url": "data:image/png;base64,AAAA",
                        "detail": "auto",
                    },
                ],
            },
        ],
        # The API keeps every response for 30 days unless told not to.
        "store": False,
        "max_output_tokens": 50,
        "reasoning": {"effort": "low"},
        "safety_identifier": "someone",
        "prompt_cache_key": "app:family",
    }


@respx.mock
@pytest.mark.parametrize(
    ("model", "effort", "transforms"),
    [
        ("openai/gpt-6-luna", "none", []),
        ("openai/gpt-6.1-terra", "none", []),
        ("openai/gpt-6.2-sol", "low", ["reasoning_kept_low"]),
        ("openai/gpt-6.2-astra", "low", ["reasoning_kept_low"]),
    ],
)
async def test_each_model_is_sent_only_an_effort_that_it_takes(
    model: str, effort: str, transforms: list[str]
) -> None:
    # Regression: switching thinking off was the effort 'none' on every model, which the last
    # two refuse, and 'minimal' went out as it came, which no page of a GPT-6 model lists.
    route = respx.post(f"{BASE}/responses").mock(
        return_value=response_for(fixture("openai_responses", "text"))
    )
    entry = CATALOG.get(model)
    assert entry is not None
    for asked, sends, recorded in (
        (ReasoningConfig(kind="disabled"), effort, transforms),
        (ReasoningConfig(effort="none"), effort, transforms),
        (ReasoningConfig(effort="minimal"), "low", []),
    ):
        resp = await adapter(**entry.capabilities.model_dump()).complete(
            preq(params=GenerationParams(reasoning=asked)), deadline()
        )
        assert sent(route)["reasoning"] == {"effort": sends}
        assert resp.transforms == recorded


@respx.mock
async def test_tool_calls_and_tool_results_become_items() -> None:
    # Regression: OpenAI's GPT-6 models refused function tools over Chat Completions,
    # so the catalog kept every request with tools away from them.
    route = respx.post(f"{BASE}/responses").mock(
        return_value=response_for(fixture("openai_responses", "tool_calls"))
    )
    strict = WEATHER.model_copy(update={"name": "strict_weather", "strict": True})
    request = preq(
        messages=[
            Message(role="user", parts=[TextPart(text="Weather in Paris?")]),
            Message(
                role="assistant",
                parts=[TextPart(text="Let me look.")],
                tool_calls=[
                    ToolCall(id="call_1", name="get_weather", arguments='{"city":"Paris"}')
                ],
            ),
            Message(
                role="tool",
                parts=[ToolResultPart(tool_call_id="call_1", content=[TextPart(text="18 C")])],
            ),
            Message(role="user", parts=[TextPart(text="And Rome?")]),
        ],
        tools=[WEATHER, strict],
        params=GenerationParams(
            tool_choice=ToolChoice(mode="tool", name="get_weather"), parallel_tool_calls=False
        ),
    )
    resp = await adapter().complete(request, deadline())
    assert [(c.id, c.name, json.loads(c.arguments)) for c in resp.message.tool_calls] == [
        ("call_paris", "get_weather", {"city": "Paris"}),
        ("call_rome", "get_weather", {"city": "Rome"}),
    ]
    assert resp.finish_reason == "tool_calls"
    body = sent(route)
    assert body["input"][1:] == [
        {"role": "assistant", "content": "Let me look."},
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "get_weather",
            "arguments": '{"city":"Paris"}',
        },
        {"type": "function_call_output", "call_id": "call_1", "output": "18 C"},
        {"role": "user", "content": "And Rome?"},
    ]
    # A tool the client did not make strict says so, because the API would make it strict.
    assert body["tools"][0] == {
        "type": "function",
        "name": "get_weather",
        "description": "The weather in a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        "strict": False,
    }
    assert body["tools"][1]["strict"] is True
    assert body["tools"][1]["parameters"] == {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "additionalProperties": False,
        "required": ["city"],
    }
    assert body["tool_choice"] == {"type": "function", "name": "get_weather"}
    assert body["parallel_tool_calls"] is False
    assert resp.transforms == ["schema_closed", "schema_required_all"]


@respx.mock
async def test_json_schema_and_what_the_api_cannot_take() -> None:
    route = respx.post(f"{BASE}/responses").mock(
        return_value=response_for(fixture("openai_responses", "text"))
    )
    schema = {"type": "object", "properties": {"capital": {"type": "string"}}}
    request = preq(
        limit=8,
        params=GenerationParams(
            temperature=0.0,
            seed=7,
            stop=["\n"],
            response_format=ResponseFormat(
                type="json_schema", name="capital", schema=schema, strict=True
            ),
        ),
    )
    resp = await adapter(sampling=False).complete(request, deadline())
    body = sent(route)
    assert body["text"] == {
        "format": {
            "type": "json_schema",
            "name": "capital",
            "schema": {**schema, "additionalProperties": False, "required": ["capital"]},
            "strict": True,
        }
    }
    assert "temperature" not in body
    assert "seed" not in body
    assert "stop" not in body
    # The API refuses an output limit under 16 tokens.
    assert body["max_output_tokens"] == 16
    assert resp.transforms == [
        "output_limit_raised",
        "dropped_sampling_params",
        "dropped_seed",
        "stop_emulated",
        "schema_closed",
        "schema_required_all",
    ]
    await adapter().complete(preq(params=GenerationParams(temperature=0.5)), deadline())
    assert sent(route)["temperature"] == 0.5


@respx.mock
async def test_incomplete_refused_and_failed_answers() -> None:
    respx.post(f"{BASE}/responses").mock(
        side_effect=[
            response_for(fixture("openai_responses", "incomplete")),
            response_for(fixture("openai_responses", "refusal")),
            response_for(fixture("openai_responses", "failed")),
        ]
    )
    cut = await adapter().complete(preq(), deadline())
    assert (cut.finish_reason, cut.message.text()) == ("length", "Once upon a")
    refused = await adapter().complete(preq(), deadline())
    assert (refused.finish_reason, refused.message.text()) == (
        "content_filter",
        "I can't help with that.",
    )
    with pytest.raises(UpstreamServerError):
        await adapter().complete(preq(), deadline())


@respx.mock
async def test_streams_of_text_and_of_tool_calls() -> None:
    respx.post(f"{BASE}/responses").mock(
        side_effect=[
            response_for(fixture("openai_responses", "stream_text")),
            response_for(fixture("openai_responses", "stream_tool_calls")),
        ]
    )
    stream = preq(stream=True, params=GenerationParams(temperature=0.0))
    events = [e async for e in adapter(sampling=False).stream(stream, deadline())]
    assert isinstance(events[0], StreamStart)
    assert events[0].id == "resp_stream_1"
    assert events[0].transforms == ("dropped_sampling_params",)
    assert "".join(e.text for e in events if isinstance(e, TextDelta)) == "Hello!"
    assert [e.finish_reason for e in events if isinstance(e, Finish)] == ["stop"]
    usage = next(e.usage for e in events if isinstance(e, UsageEvent))
    assert (usage.output_tokens, usage.reasoning_tokens) == (91, 78)
    calls = [e async for e in adapter().stream(preq(stream=True, tools=[WEATHER]), deadline())]
    deltas = [e for e in calls if isinstance(e, ToolCallDelta)]
    assert [(e.index, e.id, e.name) for e in deltas if e.id] == [
        (0, "call_paris", "get_weather"),
        (1, "call_rome", "get_weather"),
    ]
    # The second call's arguments arrive only in its final events.
    assert [json.loads("".join(e.arguments for e in deltas if e.index == i)) for i in (0, 1)] == [
        {"city": "Paris"},
        {"city": "Rome"},
    ]
    assert [e.finish_reason for e in calls if isinstance(e, Finish)] == ["tool_calls"]


@respx.mock
async def test_stream_errors_and_cut_streams() -> None:
    respx.post(f"{BASE}/responses").mock(
        side_effect=[
            response_for(fixture("openai_responses", "stream_error")),
            response_for(fixture("openai_responses", "stream_cut")),
        ]
    )
    for _ in range(2):
        with pytest.raises(StreamInterrupted):
            _ = [e async for e in adapter().stream(preq(stream=True), deadline())]


@pytest.mark.parametrize(
    ("name", "error"),
    [
        ("error_rate_limit", RateLimited),
        ("error_quota", AuthFailed),
        ("error_context_length", ContextLengthExceeded),
    ],
)
@respx.mock
async def test_errors_come_back_as_from_chat_completions(name: str, error: type[Exception]) -> None:
    respx.post(f"{BASE}/responses").mock(return_value=response_for(fixture("openai", name)))
    with pytest.raises(error):
        await adapter().complete(preq(), deadline())
    respx.post(f"{BASE}/responses").mock(return_value=response_for(fixture("openai", name)))
    with pytest.raises(error):
        _ = [e async for e in adapter().stream(preq(stream=True), deadline())]


@respx.mock
async def test_stop_sequences_are_emulated_whole_and_streamed() -> None:
    # Regression: the Responses API has no stop sequences, so the adapter dropped them and
    # an answer ran on past the point where the client asked it to end.
    route = respx.post(f"{BASE}/responses").mock(
        side_effect=[
            response_for(fixture("openai_responses", "text")),
            response_for(fixture("openai_responses", "stream_text")),
        ]
    )
    asked = GenerationParams(stop=["there"])
    whole = await adapter().complete(preq(params=asked), deadline())
    assert "stop" not in sent(route)
    assert whole.message.text() == "Hello "
    assert (whole.finish_reason, whole.stop_sequence) == ("stop", "there")
    assert whole.transforms == ["stop_emulated"]
    events = [
        e
        async for e in adapter().stream(
            preq(stream=True, params=GenerationParams(stop=["lo"])), deadline()
        )
    ]
    assert "".join(e.text for e in events if isinstance(e, TextDelta)) == "Hel"
    finish = next(e for e in events if isinstance(e, Finish))
    assert (finish.finish_reason, finish.stop_sequence) == ("stop", "lo")
    # The rest of the stream is still read, so the usage stays exact.
    assert any(isinstance(e, UsageEvent) for e in events)
