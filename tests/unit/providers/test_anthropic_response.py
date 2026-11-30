from __future__ import annotations

import json

from switchyard.core.types import (
    CanonicalResponse,
    Finish,
    Message,
    ReasoningDelta,
    ReasoningPart,
    StreamError,
    StreamStart,
    TextDelta,
    TextPart,
    ToolCall,
    ToolCallDelta,
    Usage,
    UsageEvent,
)
from switchyard.providers.translate.anthropic_response import (
    AnthropicEventParser,
    AnthropicStreamEncoder,
    map_stop,
    normalize_usage,
    parse_response,
    render_response,
    stop_reason_for,
    usage_to_anthropic,
)


def test_usage_follows_the_current_api() -> None:
    usage = normalize_usage(
        {
            "input_tokens": 10,
            "cache_read_input_tokens": 100,
            "cache_creation_input_tokens": 50,
            "cache_creation": {"ephemeral_5m_input_tokens": 20, "ephemeral_1h_input_tokens": 30},
            "output_tokens": 40,
            "output_tokens_details": {"thinking_tokens": 25},
        }
    )
    assert usage == Usage(
        input_tokens=160,
        cached_input_tokens=100,
        cache_write_tokens=50,
        cache_write_ttl="mixed",
        cache_write_1h_tokens=30,
        output_tokens=40,
        reasoning_tokens=25,
    )
    assert (
        normalize_usage(
            {"input_tokens": 1, "output_tokens": 1, "cache_creation_input_tokens": 5}
        ).cache_write_ttl
        == "5m"
    )  # type: ignore[union-attr]
    assert (
        normalize_usage(
            {
                "input_tokens": 1,
                "output_tokens": 1,
                "cache_creation_input_tokens": 5,
                "cache_creation": {"ephemeral_1h_input_tokens": 5},
            }
        ).cache_write_ttl
        == "1h"
    )  # type: ignore[union-attr]
    assert normalize_usage(None) is None
    back = usage_to_anthropic(usage)
    assert back["input_tokens"] == 10
    assert back["cache_creation"] == {
        "ephemeral_5m_input_tokens": 20,
        "ephemeral_1h_input_tokens": 30,
    }
    assert back["output_tokens_details"] == {"thinking_tokens": 25}


def test_stop_reason_maps_both_ways() -> None:
    assert [
        map_stop(r)
        for r in (
            "end_turn",
            "stop_sequence",
            "max_tokens",
            "tool_use",
            "refusal",
            "pause_turn",
            "model_context_window_exceeded",
            None,
            "odd",
        )
    ] == [
        "stop",
        "stop",
        "length",
        "tool_calls",
        "content_filter",
        "stop",
        "length",
        "stop",
        "stop",
    ]
    assert stop_reason_for("stop", None) == "end_turn"
    assert stop_reason_for("stop", "END") == "stop_sequence"
    assert stop_reason_for("length", None) == "max_tokens"
    assert stop_reason_for("tool_calls", None) == "tool_use"
    assert stop_reason_for("content_filter", None) == "refusal"


def test_parse_and_render_a_message() -> None:
    body = {
        "id": "msg_1",
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "content": [
            {"type": "thinking", "thinking": "plan", "signature": "sig"},
            {"type": "redacted_thinking", "data": "xyz"},
            {"type": "text", "text": "calling"},
            {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {"a": 1}},
        ],
        "usage": {"input_tokens": 3, "output_tokens": 4},
    }
    resp = parse_response(body, backend_id="anthropic", catalog_model="anthropic/claude-x")
    assert resp.finish_reason == "tool_calls"
    assert resp.message.tool_calls[0].arguments == '{"a":1}'
    out = render_response(resp, response_id="msg_out")
    assert [b["type"] for b in out["content"]] == [
        "thinking",
        "redacted_thinking",
        "text",
        "tool_use",
    ]
    assert out["content"][0]["signature"] == "sig"
    assert out["stop_reason"] == "tool_use"
    emulated = parse_response(
        {
            "content": [{"type": "tool_use", "id": "t", "name": "emit_result", "input": {"x": 2}}],
            "stop_reason": "tool_use",
        },
        backend_id="b",
        catalog_model="m",
        json_tool=True,
    )
    assert json.loads(emulated.message.text()) == {"x": 2}
    assert emulated.finish_reason == "stop"
    assert parse_response({"content": []}, backend_id="b", catalog_model="m").usage.estimated


def test_render_keeps_bad_tool_arguments_visible_and_signs_foreign_reasoning() -> None:
    resp = CanonicalResponse(
        id="x",
        model="local/m",
        backend_id="vllm",
        finish_reason="stop",
        usage=Usage(input_tokens=1, output_tokens=1),
        message=Message(
            role="assistant",
            parts=[
                ReasoningPart(origin_provider="vllm", origin_model="local/m", text="t"),
                TextPart(text="a"),
            ],
            tool_calls=[ToolCall(id="c", name="f", arguments="{oops")],
        ),
        stop_sequence=None,
    )
    out = render_response(resp, response_id="m1")
    assert out["content"][0]["signature"].startswith("sy:vllm:local/m:")
    assert out["content"][-1]["input"] == {"_raw_arguments": "{oops"}


EVENTS = [
    {
        "type": "message_start",
        "message": {
            "id": "msg_s",
            "usage": {"input_tokens": 9, "output_tokens": 1, "cache_read_input_tokens": 4},
        },
    },
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "thinking", "thinking": ""},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "thinking_delta", "thinking": "hm"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "signature_delta", "signature": "sig"},
    },
    {"type": "content_block_stop", "index": 0},
    {
        "type": "content_block_start",
        "index": 1,
        "content_block": {"type": "redacted_thinking", "data": "r"},
    },
    {"type": "content_block_start", "index": 2, "content_block": {"type": "text", "text": "Hi"}},
    {"type": "content_block_delta", "index": 2, "delta": {"type": "text_delta", "text": " there"}},
    {
        "type": "content_block_start",
        "index": 3,
        "content_block": {"type": "tool_use", "id": "toolu_9", "name": "f", "input": {}},
    },
    {
        "type": "content_block_delta",
        "index": 3,
        "delta": {"type": "input_json_delta", "partial_json": '{"a":'},
    },
    {
        "type": "content_block_delta",
        "index": 3,
        "delta": {"type": "input_json_delta", "partial_json": "1}"},
    },
    {
        "type": "content_block_delta",
        "index": 7,
        "delta": {"type": "input_json_delta", "partial_json": "ignored"},
    },
    {"type": "ping"},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "tool_use", "stop_sequence": None},
        "usage": {"output_tokens": 30},
    },
]


def test_event_parser_reads_a_full_stream() -> None:
    parser = AnthropicEventParser(catalog_model="anthropic/claude-x")
    events = [e for raw in EVENTS for e in parser.parse(raw)]
    kinds = [type(e).__name__ for e in events]
    assert kinds == [
        "StreamStart",
        "ReasoningDelta",
        "ReasoningDelta",
        "ReasoningDelta",
        "TextDelta",
        "TextDelta",
        "ToolCallDelta",
        "ToolCallDelta",
        "ToolCallDelta",
        "Finish",
        "UsageEvent",
    ]
    usage = events[-1]
    assert isinstance(usage, UsageEvent)
    assert usage.usage.input_tokens == 13
    assert usage.usage.output_tokens == 30


def test_event_parser_turns_the_json_tool_into_text() -> None:
    parser = AnthropicEventParser(catalog_model="m", json_tool=True)
    raw = [
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "t", "name": "emit_result", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": "{}"},
        },
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {}},
    ]
    events = [e for r in raw for e in parser.parse(r)]
    assert events[0] == TextDelta(text="{}")
    assert isinstance(events[1], Finish)
    assert events[1].finish_reason == "stop"


def _sse_names(chunks: list[bytes]) -> list[str]:
    return [
        line[7:] for c in chunks for line in c.decode().splitlines() if line.startswith("event: ")
    ]


def test_encoder_writes_the_event_sequence_sdks_expect() -> None:
    enc = AnthropicStreamEncoder(response_id="msg_x", model="fake/large", input_estimate=12)
    chunks: list[bytes] = []
    for ev in [
        StreamStart(id="s", model="fake/large"),
        ReasoningDelta(text="plan"),
        ReasoningDelta(signature="sig"),
        TextDelta(text="Hi"),
        ToolCallDelta(index=0, id="c", name="f", arguments='{"a"'),
        ToolCallDelta(index=0, arguments=":1}"),
        ReasoningDelta(redacted="opaque"),
        Finish(finish_reason="tool_calls"),
        UsageEvent(usage=Usage(input_tokens=20, cached_input_tokens=5, output_tokens=7)),
    ]:
        chunks += enc.encode(ev)
    chunks += enc.end()
    names = _sse_names(chunks)
    assert names[:2] == ["message_start", "ping"]
    assert names[-2:] == ["message_delta", "message_stop"]
    text = b"".join(chunks).decode()
    assert '"stop_reason":"tool_use"' in text
    assert '"input_tokens":15' in text
    assert names.count("content_block_start") == names.count("content_block_stop") == 4


def test_encoder_signs_unsigned_thinking_and_reports_errors() -> None:
    enc = AnthropicStreamEncoder(response_id="m", model="local/m", input_estimate=1)
    chunks = enc.encode(ReasoningDelta(text="t")) + enc.encode(
        StreamError(code="stream_interrupted", message="boom")
    )
    text = b"".join(chunks).decode()
    assert "sy:anthropic:local/m:" in text
    assert "event: error" in text
    empty = AnthropicStreamEncoder(response_id="m", model="x", input_estimate=0)
    assert _sse_names(empty.end()) == ["message_start", "ping", "message_delta", "message_stop"]
