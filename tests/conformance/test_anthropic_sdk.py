"""The Anthropic half of the SDK conformance suite, run with the real `anthropic` package.

Every request here reaches an OpenAI-compatible fake backend through the
gateway, which is the cross-format case of design section 20.4, an Anthropic
client reaching an OpenAI-compatible model.
"""

from __future__ import annotations

import anthropic
import pytest
from anthropic import Anthropic

BAD_KEY = "syk_" + "y" * 43  # pragma: allowlist secret
TOOLS = [
    {
        "name": "get_weather",
        "description": "Weather for a city",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
]
LONG_SYSTEM = "You are a careful assistant who answers briefly. " * 40


@pytest.fixture
def client(smoke_target: tuple[str, str]) -> Anthropic:
    url, key = smoke_target
    return Anthropic(base_url=url, api_key=key, max_retries=0)


def test_non_streaming_message_with_a_system_prompt(client: Anthropic) -> None:
    msg = client.messages.create(
        model="fake/small",
        max_tokens=256,
        system="Be brief.",
        messages=[{"role": "user", "content": "Say hello"}],
    )
    assert msg.type == "message"
    assert msg.content[0].type == "text"
    assert msg.content[0].text
    assert msg.stop_reason == "end_turn"
    assert msg.usage.output_tokens > 0


def test_streaming_events_arrive_in_order(client: Anthropic) -> None:
    events = list(
        client.messages.create(
            model="fake/large",
            max_tokens=512,
            messages=[{"role": "user", "content": "Tell me a story"}],
            stream=True,
        )
    )
    kinds = [e.type for e in events]
    assert kinds[0] == "message_start"
    assert kinds[-2:] == ["message_delta", "message_stop"]
    body = [k for k in kinds if k.startswith("content_block")]
    assert body[0] == "content_block_start"
    assert body[-1] == "content_block_stop"
    with client.messages.stream(
        model="fake/small", max_tokens=256, messages=[{"role": "user", "content": "hi"}]
    ) as stream:
        final = stream.get_final_message()
    assert final.content[0].type == "text"
    assert final.usage.output_tokens > 0
    assert final.usage.input_tokens > 0


def test_tool_use_and_tool_result(client: Anthropic) -> None:
    first = client.messages.create(
        model="fake/small",
        max_tokens=256,
        tools=TOOLS,
        messages=[{"role": "user", "content": "get_weather for Paris"}],
    )  # type: ignore[arg-type]
    assert first.stop_reason == "tool_use"
    use = next(b for b in first.content if b.type == "tool_use")
    assert use.name == "get_weather"
    assert use.input == {"city": "value"}
    follow = client.messages.create(
        model="fake/small",
        max_tokens=256,
        tools=TOOLS,  # type: ignore[arg-type]
        messages=[
            {"role": "user", "content": "get_weather for Paris"},
            {"role": "assistant", "content": first.content},  # type: ignore[typeddict-item]
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": use.id, "content": "sunny"}],
            },
        ],
    )
    assert follow.content[0].type == "text"
    assert follow.stop_reason == "end_turn"


def test_cache_control_is_accepted_and_cached_tokens_are_reported(client: Anthropic) -> None:
    system = [{"type": "text", "text": LONG_SYSTEM, "cache_control": {"type": "ephemeral"}}]
    messages = [{"role": "user", "content": "first question"}]
    client.messages.create(model="fake/small", max_tokens=64, system=system, messages=messages)  # type: ignore[arg-type]
    again = client.messages.create(
        model="fake/small", max_tokens=64, system=system, messages=messages
    )  # type: ignore[arg-type]
    assert (again.usage.cache_read_input_tokens or 0) > 0


def test_thinking_blocks_carry_a_signature(client: Anthropic) -> None:
    msg = client.messages.create(
        model="fake/large",
        max_tokens=1024,
        thinking={"type": "adaptive"},
        messages=[{"role": "user", "content": "Think, then answer"}],
    )
    thinking = [b for b in msg.content if b.type == "thinking"]
    assert thinking
    assert thinking[0].signature.startswith("sy:fake:fake/large:")
    again = client.messages.create(
        model="fake/large",
        max_tokens=1024,
        thinking={"type": "adaptive"},
        messages=[
            {"role": "user", "content": "Think, then answer"},
            {"role": "assistant", "content": msg.content},
            {"role": "user", "content": "and again"},
        ],  # type: ignore[typeddict-item]
    )
    assert again.content


def test_count_tokens(client: Anthropic) -> None:
    count = client.messages.count_tokens(
        model="fake/small", messages=[{"role": "user", "content": "How many tokens is this?"}]
    )
    assert count.input_tokens > 0


def test_errors_raise_the_right_sdk_classes(
    client: Anthropic, smoke_target: tuple[str, str]
) -> None:
    url, _ = smoke_target
    with pytest.raises(anthropic.AuthenticationError):
        Anthropic(base_url=url, api_key=BAD_KEY, max_retries=0).messages.create(
            model="fake/small", max_tokens=16, messages=[{"role": "user", "content": "x"}]
        )
    with pytest.raises(anthropic.BadRequestError) as info:
        client.messages.create(
            model="fake/small",
            max_tokens=16,
            messages=[{"role": "user", "content": "x"}],
            extra_body={"switchyard": {"bogus": 1}},
        )
    assert "switchyard.bogus" in str(info.value)
    with pytest.raises(anthropic.NotFoundError):
        client.messages.create(
            model="nope/model", max_tokens=16, messages=[{"role": "user", "content": "x"}]
        )


def test_overload_raises_overloaded_error(client: Anthropic, smoke_target: tuple[str, str]) -> None:
    import threading

    from openai import OpenAI

    url, key = smoke_target
    hung = OpenAI(
        base_url=f"{url}/v1",
        api_key=key,
        max_retries=0,
        default_headers={"x-switchyard-app": "eval"},
    )
    errors: list[BaseException] = []

    def hold() -> None:
        try:
            hung.chat.completions.create(
                model="fake/small",
                messages=[{"role": "user", "content": "hold"}],
                metadata={"eval_fault": "slow"},
            )
        except Exception as exc:  # a held request should succeed, so keep any error for the assert
            errors.append(exc)

    threads = [threading.Thread(target=hold) for _ in range(4)]
    for thread in threads:
        thread.start()
    import time

    time.sleep(0.8)
    try:
        with pytest.raises(anthropic.OverloadedError) as info:
            client.messages.create(
                model="fake/small", max_tokens=16, messages=[{"role": "user", "content": "x"}]
            )
        assert info.value.status_code == 529
        assert int(info.value.response.headers["retry-after"]) >= 1
    finally:
        for thread in threads:
            thread.join(timeout=15)
    assert errors == []


def test_routed_message_with_its_trace(client: Anthropic) -> None:
    raw = client.messages.with_raw_response.create(
        model="switchyard/auto",
        max_tokens=64,
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        extra_body={"switchyard": {"include_trace": True}},
    )
    message = raw.parse()
    assert message.content
    assert raw.headers["x-switchyard-router"] == "prior@catalog"
    extra = message.model_extra or {}
    assert extra["switchyard"]["decision"]["policy"]["name"] == "balanced"
