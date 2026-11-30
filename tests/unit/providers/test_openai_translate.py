from __future__ import annotations

import copy
from datetime import UTC, datetime
from typing import Any

import pytest

from switchyard.core.errors import InvalidRequestError
from switchyard.core.types import (
    CanonicalResponse,
    Finish,
    ImagePart,
    Message,
    ReasoningDelta,
    ReasoningPart,
    StreamError,
    StreamStart,
    TextDelta,
    TextPart,
    TokenLogprob,
    ToolCall,
    ToolCallDelta,
    ToolResultPart,
    TopLogprob,
    Usage,
    UsageEvent,
)
from switchyard.providers.translate.openai_chat import normalize_body, parse_request, render_request
from switchyard.providers.translate.openai_response import (
    OpenAIChunkParser,
    OpenAIStreamEncoder,
    map_finish,
    normalize_usage,
    parse_response,
    render_response,
)

T0 = datetime(2026, 1, 1, tzinfo=UTC)


def parse(body: dict[str, Any], **kw: Any):
    return parse_request(body, request_id="r1", received_at=T0, **kw)


FULL = {
    "model": "fake/small",
    "messages": [
        {"role": "system", "content": "be brief"},
        {
            "role": "developer",
            "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AAAA", "detail": "low"},
                },
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "get", "arguments": '{"x": 1}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "42"},
        {"role": "system", "content": "late system note"},
        {"role": "user", "content": "thanks", "name": "pat"},
    ],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "get",
                "description": "fetch",
                "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}},
                "strict": True,
            },
        }
    ],
    "tool_choice": {"type": "function", "function": {"name": "get"}},
    "parallel_tool_calls": False,
    "response_format": {
        "type": "json_schema",
        "json_schema": {"name": "s", "schema": {"type": "object"}, "strict": True},
    },
    "stream": True,
    "stream_options": {"include_usage": True},
    "temperature": 0.2,
    "top_p": 0.9,
    "max_completion_tokens": 50,
    "stop": "END",
    "seed": 7,
    "logprobs": True,
    "top_logprobs": 2,
    "reasoning_effort": "low",
    "user": "u1",
    "metadata": {"k": "v"},
    "prompt_cache_key": "pck",
    "switchyard": {"task": "extract", "tags": {"family": "x"}},
}


def test_full_body_parses_into_the_canonical_form() -> None:
    req = parse(FULL)
    assert [b.role for b in req.system] == ["system", "developer"]
    assert [m.role for m in req.messages] == ["user", "assistant", "tool", "system", "user"]
    image = req.messages[0].parts[1]
    assert isinstance(image, ImagePart)
    assert (image.source, image.media_type, image.data) == ("base64", "image/png", "AAAA")
    assert req.messages[1].tool_calls[0].arguments == '{"x": 1}'
    assert isinstance(req.messages[2].parts[0], ToolResultPart)
    assert req.params.max_output_tokens == 50
    assert req.params.max_tokens_field == "max_completion_tokens"
    assert req.params.stop == ["END"]
    assert req.params.stop_was_string
    assert req.params.logprobs == 2
    assert req.params.reasoning is not None
    assert req.params.reasoning.effort == "low"
    assert req.controls.task == "extract"
    assert req.cache_hints.key == "pck"
    assert req.stream_include_usage


def test_round_trip_is_lossless_for_the_full_body() -> None:
    req = parse(FULL)
    body, transforms = render_request(
        req, model=req.requested_model, include_controls=True, metadata=req.metadata
    )
    assert transforms == []
    assert normalize_body(body) == normalize_body(copy.deepcopy(FULL))


@pytest.mark.parametrize(
    ("body", "param"),
    [
        ({"model": "m", "messages": [], "frequency_penalty": 1}, "frequency_penalty"),
        ({"model": "m", "messages": [], "switchyard": {"polcy": "x"}}, "switchyard.polcy"),
        ({"model": "m", "messages": [], "stream_options": {"x": 1}}, "stream_options.x"),
        ({"messages": []}, "model"),
        ({"model": "m"}, "messages"),
        ({"model": "m", "messages": [{"role": "robot", "content": "x"}]}, "messages[0].role"),
        (
            {"model": "m", "messages": [{"role": "user", "content": [{"type": "input_audio"}]}]},
            "messages[0].content[0].type",
        ),
        (
            {"model": "m", "messages": [{"role": "user", "content": "x", "audio": {"id": "a"}}]},
            "messages[0].audio",
        ),
        (
            {"model": "m", "messages": [{"role": "tool", "content": "x"}]},
            "messages[0].tool_call_id",
        ),
        ({"model": "m", "messages": [], "tools": [{"type": "web_search"}]}, "tools[0].type"),
        (
            {"model": "m", "messages": [], "response_format": {"type": "xml"}},
            "response_format.type",
        ),
        ({"model": "m", "messages": [], "metadata": {"a": 1}}, "metadata"),
        ({"model": "m", "messages": "nope"}, "messages"),
    ],
)
def test_unsupported_input_names_the_parameter(body: dict[str, Any], param: str) -> None:
    with pytest.raises(InvalidRequestError) as info:
        parse(body)
    assert info.value.param == param


def test_lenient_mode_ignores_unknown_parameters_and_null_fields() -> None:
    req = parse(
        {
            "model": "m",
            "messages": [{"role": "assistant", "content": "x", "refusal": None}],
            "frequency_penalty": 1,
        },
        strict=False,
    )
    assert req.messages[0].text() == "x"
    strict = parse(
        {
            "model": "m",
            "messages": [{"role": "user", "content": "x", "refusal": None, "annotations": []}],
        }
    )
    assert strict.messages[0].text() == "x"


def test_tool_pairing_errors_become_400() -> None:
    body = {"model": "m", "messages": [{"role": "tool", "tool_call_id": "nope", "content": "x"}]}
    with pytest.raises(InvalidRequestError):
        parse(body)


def test_rendering_for_an_upstream_uses_its_output_field_and_drops_reasoning() -> None:
    req = parse(
        {"model": "fake/small", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 9}
    )
    req = req.model_copy(
        update={
            "messages": [
                *req.messages,
                Message(
                    role="assistant",
                    parts=[
                        ReasoningPart(origin_provider="anthropic", origin_model="m", text="t"),
                        TextPart(text="ok"),
                    ],
                ),
            ]
        }
    )
    body, transforms = render_request(
        req,
        model="up",
        max_output_tokens=5,
        max_tokens_param="max_completion_tokens",
        stream=True,
        include_usage=True,
    )
    assert body["max_completion_tokens"] == 5
    assert body["stream_options"] == {"include_usage": True}
    assert transforms == ["dropped_reasoning"]
    assert body["messages"][-1] == {"role": "assistant", "content": "ok"}


def test_cache_control_parts_round_trip() -> None:
    body = {
        "model": "m",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "x",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            }
        ],
    }
    req = parse(body)
    part = req.messages[0].parts[0]
    assert isinstance(part, TextPart)
    assert part.cache_breakpoint
    assert part.cache_ttl == "1h"
    out, _ = render_request(req, model="m")
    assert out["messages"] == body["messages"]


def test_usage_normalization_and_finish_mapping() -> None:
    usage = normalize_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": 60},
            "completion_tokens_details": {"reasoning_tokens": 5},
        }
    )
    assert usage == Usage(
        input_tokens=100, cached_input_tokens=60, output_tokens=20, reasoning_tokens=5
    )
    assert normalize_usage(None) is None
    estimated = normalize_usage(
        {"prompt_tokens": 3, "completion_tokens": 2}, reasoning_text="x" * 40
    )
    assert estimated is not None
    assert estimated.reasoning_tokens == 2
    assert map_finish("function_call") == "tool_calls"
    assert map_finish(None) == "stop"
    assert map_finish("weird") == "stop"


def test_response_parse_and_render() -> None:
    body = {
        "id": "x1",
        "created": 5,
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "hi",
                    "reasoning_content": "think",
                    "tool_calls": [
                        {
                            "id": "c",
                            "type": "function",
                            "function": {"name": "f", "arguments": "{}"},
                        }
                    ],
                },
                "logprobs": {
                    "content": [
                        {
                            "token": "hi",
                            "logprob": -0.1,
                            "top_logprobs": [{"token": "hi", "logprob": -0.1}],
                        }
                    ]
                },
            }
        ],
        "usage": {"prompt_tokens": 4, "completion_tokens": 3},
    }
    resp = parse_response(body, backend_id="b", catalog_model="fake/small", origin_provider="vllm")
    assert resp.message.text() == "hi"
    assert isinstance(resp.message.parts[0], ReasoningPart)
    assert resp.finish_reason == "tool_calls"
    assert resp.logprobs
    assert resp.logprobs[0].token == "hi"
    out = render_response(resp, response_id="chatcmpl-1", created=9)
    assert out["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "f"
    assert out["usage"]["total_tokens"] == 7
    assert out["choices"][0]["logprobs"]["content"][0]["token"] == "hi"
    bare = parse_response(
        {"choices": [{"message": {"content": "abcdefgh"}}]},
        backend_id="b",
        catalog_model="m",
        origin_provider="g",
    )
    assert bare.usage.estimated
    assert bare.usage.output_tokens == 2


def test_chunk_parser_and_encoder() -> None:
    parser = OpenAIChunkParser(catalog_model="fake/small")
    events = parser.parse(
        {"id": "s1", "choices": [{"delta": {"role": "assistant", "content": "he"}}]}
    )
    assert isinstance(events[0], StreamStart)
    assert events[1] == TextDelta(text="he")
    events = parser.parse(
        {
            "choices": [
                {
                    "delta": {
                        "reasoning": "r",
                        "tool_calls": [
                            {"index": 0, "id": "c", "function": {"name": "f", "arguments": "{"}}
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
    )
    assert [type(e).__name__ for e in events] == ["ReasoningDelta", "ToolCallDelta", "Finish"]
    events = parser.parse({"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
    assert isinstance(events[0], UsageEvent)

    enc = OpenAIStreamEncoder(response_id="id", model="fake/small", created=1, include_usage=True)
    chunks = []
    for ev in [
        StreamStart(id="s", model="fake/small"),
        TextDelta(text="a"),
        ReasoningDelta(text="hidden"),
        ToolCallDelta(index=0, id="c", name="f", arguments="{"),
        ToolCallDelta(index=0, arguments="}"),
        Finish(finish_reason="cancelled"),
        UsageEvent(usage=Usage(input_tokens=1, output_tokens=1)),
        StreamError(code="stream_interrupted", message="boom"),
    ]:
        chunks.extend(enc.encode(ev))
    text = b"".join(chunks).decode()
    assert '"role":"assistant"' in text
    assert "hidden" not in text
    assert '"finish_reason":"stop"' in text
    assert '"usage"' in text
    assert "stream_interrupted" in text
    assert enc.done() == b"data: [DONE]\n\n"
    quiet = OpenAIStreamEncoder(response_id="id", model="m", created=1, include_usage=False)
    assert quiet.encode(UsageEvent(usage=Usage(input_tokens=1, output_tokens=1))) == [quiet.start()]


def test_render_response_handles_text_with_logprobs_and_no_tools() -> None:
    resp = CanonicalResponse(
        id="x",
        model="m",
        backend_id="b",
        message=Message(
            role="assistant",
            parts=[TextPart(text="ok")],
            tool_calls=[ToolCall(id="c", name="f", arguments="{}")],
        ),
        finish_reason="error",
        usage=Usage(input_tokens=1, output_tokens=1),
        logprobs=[
            TokenLogprob(token="ok", logprob=-0.2, top=[TopLogprob(token="ok", logprob=-0.2)])
        ],
    )
    out = render_response(resp, response_id="r", created=1)
    assert out["choices"][0]["finish_reason"] == "stop"
    assert out["choices"][0]["message"]["content"] == "ok"
