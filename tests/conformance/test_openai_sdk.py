"""The OpenAI half of the SDK conformance suite, run with the real `openai` package."""

from __future__ import annotations

import json

import openai
import pytest
from openai import OpenAI

BAD_KEY = "syk_" + "x" * 43  # pragma: allowlist secret
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Time in a zone",
            "parameters": {
                "type": "object",
                "properties": {"tz": {"type": "string"}},
                "required": ["tz"],
            },
        },
    },
]


@pytest.fixture
def client(smoke_target: tuple[str, str]) -> OpenAI:
    url, key = smoke_target
    return OpenAI(base_url=f"{url}/v1", api_key=key, max_retries=0)


def test_non_streaming_text(client: OpenAI) -> None:
    resp = client.chat.completions.create(
        model="fake/small", messages=[{"role": "user", "content": "Say hello"}]
    )
    assert resp.choices[0].message.content
    assert resp.choices[0].finish_reason == "stop"
    assert resp.usage is not None
    assert resp.usage.completion_tokens > 0


def test_streaming_with_usage(client: OpenAI) -> None:
    stream = client.chat.completions.create(
        model="fake/large",
        messages=[{"role": "user", "content": "Tell me a story"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    text, usage, finish = "", None, None
    for chunk in stream:
        if chunk.usage is not None:
            usage = chunk.usage
        for choice in chunk.choices:
            text += choice.delta.content or ""
            finish = choice.finish_reason or finish
    assert text
    assert finish == "stop"
    assert usage is not None
    assert usage.completion_tokens > 0


def test_single_and_parallel_tool_calls_with_results(client: OpenAI) -> None:
    messages: list[dict[str, object]] = [
        {"role": "user", "content": "Call get_weather and get_time please"}
    ]
    resp = client.chat.completions.create(model="fake/small", messages=messages, tools=TOOLS)  # type: ignore[arg-type]
    calls = resp.choices[0].message.tool_calls or []
    assert [c.function.name for c in calls] == ["get_weather", "get_time"]
    assert resp.choices[0].finish_reason == "tool_calls"
    messages.append(resp.choices[0].message.model_dump(exclude_none=True))
    for call in calls:
        messages.append({"role": "tool", "tool_call_id": call.id, "content": "ok"})
    final = client.chat.completions.create(model="fake/small", messages=messages, tools=TOOLS)  # type: ignore[arg-type]
    assert final.choices[0].message.content
    single = client.chat.completions.create(
        model="fake/small",
        messages=[{"role": "user", "content": "get_weather now"}],
        tools=TOOLS,
        parallel_tool_calls=False,
    )  # type: ignore[arg-type]
    assert len(single.choices[0].message.tool_calls or []) == 1


def test_streamed_tool_calls(client: OpenAI) -> None:
    stream = client.chat.completions.create(
        model="fake/small",
        messages=[{"role": "user", "content": "get_weather in Oslo"}],
        tools=TOOLS,
        stream=True,
    )  # type: ignore[arg-type]
    names, args = [], ""
    for chunk in stream:
        for choice in chunk.choices:
            for call in choice.delta.tool_calls or []:
                if call.function and call.function.name:
                    names.append(call.function.name)
                if call.function and call.function.arguments:
                    args += call.function.arguments
    assert names == ["get_weather"]
    assert json.loads(args) == {"city": "value"}


def test_strict_json_schema(client: OpenAI) -> None:
    schema = {
        "type": "object",
        "properties": {
            "ticker": {"type": "string"},
            "sentiment": {"type": "string", "enum": ["up", "down"]},
        },
        "required": ["ticker", "sentiment"],
        "additionalProperties": False,
    }
    resp = client.chat.completions.create(
        model="fake/large",
        messages=[{"role": "user", "content": "Extract the ticker"}],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "signal", "schema": schema, "strict": True},
        },
    )
    value = json.loads(resp.choices[0].message.content or "")
    assert value["sentiment"] in ("up", "down")
    assert isinstance(value["ticker"], str)


def test_stop_max_completion_tokens_and_seed(client: OpenAI) -> None:
    resp = client.chat.completions.create(
        model="fake/small",
        messages=[{"role": "user", "content": "go on"}],
        max_completion_tokens=3,
        seed=7,
    )
    assert resp.choices[0].finish_reason == "length"
    stopped = client.chat.completions.create(
        model="fake/small", messages=[{"role": "user", "content": "go on"}], stop=["the"]
    )
    assert "the" not in (stopped.choices[0].message.content or "")


def test_controls_through_extra_body(client: OpenAI) -> None:
    resp = client.chat.completions.create(
        model="fake/small",
        messages=[{"role": "user", "content": "hi"}],
        extra_body={
            "switchyard": {"task": "chat", "session_id": "s-1", "tags": {"family": "smoke"}}
        },
    )
    assert resp.choices[0].message.content


def test_errors_raise_the_right_sdk_classes(client: OpenAI, smoke_target: tuple[str, str]) -> None:
    url, _ = smoke_target
    with pytest.raises(openai.AuthenticationError):
        OpenAI(
            base_url=f"{url}/v1",
            api_key=BAD_KEY,
            max_retries=0,
        ).chat.completions.create(model="fake/small", messages=[{"role": "user", "content": "x"}])
    with pytest.raises(openai.BadRequestError) as info:
        client.chat.completions.create(
            model="fake/small",
            messages=[{"role": "user", "content": "x"}],
            extra_body={"switchyard": {"bogus": 1}},
        )
    assert "switchyard.bogus" in str(info.value)
    with pytest.raises(openai.NotFoundError):
        client.chat.completions.create(
            model="nope/model", messages=[{"role": "user", "content": "x"}]
        )


def test_pydantic_ai_agent_with_one_tool(smoke_target: tuple[str, str]) -> None:
    from pydantic_ai import Agent
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    url, key = smoke_target
    model = OpenAIChatModel(
        "fake/small", provider=OpenAIProvider(base_url=f"{url}/v1", api_key=key)
    )
    agent = Agent(model)
    seen: list[str] = []

    @agent.tool_plain
    def get_weather(city: str) -> str:
        """Weather for a city."""
        seen.append(city)
        return "sunny"

    result = agent.run_sync("Use get_weather for Paris")
    assert seen
    assert result.output


def test_loop_guard_raises_permission_denied(client: OpenAI) -> None:
    body = {
        "model": "fake/small",
        "messages": [{"role": "user", "content": "same again"}],
        "extra_body": {"switchyard": {"session_id": "conformance-loop"}},
    }
    for _ in range(4):
        client.chat.completions.create(**body)  # type: ignore[call-overload]
    with pytest.raises(openai.PermissionDeniedError) as info:
        client.chat.completions.create(**body)  # type: ignore[call-overload]
    assert info.value.code == "loop_detected"


def test_client_rate_limit_raises_with_retry_after(client: OpenAI) -> None:
    limited = client.with_options(default_headers={"x-switchyard-app": "limited"})
    for i in range(2):
        limited.chat.completions.create(
            model="fake/small", messages=[{"role": "user", "content": f"limited {i}"}]
        )
    with pytest.raises(openai.RateLimitError) as info:
        limited.chat.completions.create(
            model="fake/small", messages=[{"role": "user", "content": "one too many"}]
        )
    assert int(info.value.response.headers["retry-after"]) >= 1


def test_mid_stream_error_raises_during_iteration(client: OpenAI) -> None:
    stream = client.with_options(
        default_headers={"x-switchyard-app": "eval"}
    ).chat.completions.create(
        model="fake/small",
        messages=[{"role": "user", "content": "Tell me a long story"}],
        stream=True,
        metadata={"eval_fault": "drop"},
    )
    pieces: list[str] = []

    def drain() -> None:
        for chunk in stream:
            pieces.extend(choice.delta.content or "" for choice in chunk.choices)

    with pytest.raises(openai.APIError) as info:
        drain()
    assert "".join(pieces)
    assert "stream" in str(info.value).lower() or "dropped" in str(info.value).lower()


def test_routed_request_with_its_trace_in_model_extra(client: OpenAI) -> None:
    raw = client.chat.completions.with_raw_response.create(
        model="switchyard/auto",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        extra_body={"switchyard": {"include_trace": True}},
    )
    resp = raw.parse()
    assert resp.choices[0].message.content
    assert raw.headers["x-switchyard-policy"].startswith("balanced@")
    extra = resp.model_extra or {}
    assert extra["switchyard"]["decision"]["plan"]["model"] == raw.headers["x-switchyard-model"]


def test_routed_stream(client: OpenAI) -> None:
    stream = client.chat.completions.create(
        model="switchyard/economy",
        messages=[{"role": "user", "content": "Tell me a story"}],
        stream=True,
    )
    assert "".join(c.choices[0].delta.content or "" for c in stream if c.choices)
