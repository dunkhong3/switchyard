"""Branches of the Responses API translator that the adapter's contract tests do not reach."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from switchyard.core.types import (
    CacheHints,
    CanonicalRequest,
    Finish,
    GenerationParams,
    ImagePart,
    Message,
    ReasoningConfig,
    ReasoningDelta,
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
from switchyard.providers.translate.openai_responses import (
    ResponsesEventParser,
    finish_of,
    first_stop,
    normalize_usage,
    parse_response,
    render_input,
    render_request,
    render_text_format,
    render_tool_choice,
    render_tools,
)


def request(**kw: Any) -> CanonicalRequest:
    return CanonicalRequest(
        request_id="r",
        received_at=datetime(2026, 1, 1, tzinfo=UTC),
        app="a",
        key_id="k",
        inbound="anthropic_messages",
        requested_model="openai/gpt-example",
        messages=kw.pop("messages", [Message(role="user", parts=[TextPart(text="hi")])]),
        **kw,
    )


def test_input_items_for_every_kind_of_message() -> None:
    req = request(
        system=[SystemBlock(role="developer", parts=[TextPart(text="a"), TextPart(text="b")])],
        messages=[
            Message(
                role="user",
                name="ann",
                parts=[ImagePart(source="url", data="https://x.test/a.png", detail="low")],
            ),
            Message(
                role="assistant",
                parts=[
                    ReasoningPart(origin_provider="anthropic", origin_model="m", text="hmm"),
                ],
                tool_calls=[ToolCall(id="c1", name="f", arguments="{}")],
            ),
            Message(
                role="tool",
                parts=[
                    ToolResultPart(
                        tool_call_id="c1",
                        content=[
                            TextPart(text="see"),
                            ImagePart(source="base64", media_type="image/png", data="AA"),
                        ],
                    )
                ],
            ),
            Message(role="assistant", parts=[]),
            Message(role="user", parts=[]),
        ],
    )
    items, transforms = render_input(req)
    assert items == [
        {
            "role": "developer",
            "content": [{"type": "input_text", "text": "a"}, {"type": "input_text", "text": "b"}],
        },
        {
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": "https://x.test/a.png", "detail": "low"}
            ],
        },
        {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
        {
            "type": "function_call_output",
            "call_id": "c1",
            "output": [
                {"type": "input_text", "text": "see"},
                {"type": "input_image", "image_url": "data:image/png;base64,AA", "detail": "auto"},
            ],
        },
        {"role": "assistant", "content": ""},
        {"role": "user", "content": ""},
    ]
    assert transforms == ["dropped_message_name", "dropped_reasoning"]


def test_tools_choices_and_formats() -> None:
    tools, transforms = render_tools(
        [ToolSpec(name="f", strict=True, parameters={"type": "object", "required": []})]
    )
    assert tools == [
        {
            "type": "function",
            "name": "f",
            "parameters": {"type": "object", "required": [], "additionalProperties": False},
            "strict": True,
        }
    ]
    assert transforms == ["schema_closed"]
    assert [render_tool_choice(ToolChoice(mode=m)) for m in ("auto", "none", "required")] == [
        "auto",
        "none",
        "required",
    ]
    assert render_text_format(ResponseFormat(type="json_object")) == ({"type": "json_object"}, [])
    bare = ResponseFormat(type="json_schema", description="d")
    assert render_text_format(bare) == (
        {"type": "json_schema", "name": "response", "description": "d"},
        [],
    )
    loose = ResponseFormat(type="json_schema", name="n", schema={"type": "object"}, strict=False)
    assert render_text_format(loose) == (
        {"type": "json_schema", "name": "n", "schema": {"type": "object"}, "strict": False},
        [],
    )


def test_request_fields_that_depend_on_the_client() -> None:
    long_user = "u" * 200
    body, transforms = render_request(
        request(
            params=GenerationParams(
                max_output_tokens=300,
                top_p=0.9,
                logprobs_requested=True,
                tool_choice=ToolChoice(mode="auto", disable_parallel=True),
                reasoning=ReasoningConfig(kind="disabled"),
                response_format=ResponseFormat(type="text"),
            ),
            cache_hints=CacheHints(key="client-key"),
            user=long_user,
        ),
        model="gpt-example",
        metadata={"eval_item_id": "1"},
    )
    assert body["max_output_tokens"] == 300
    assert body["top_p"] == 0.9
    assert body["tool_choice"] == "auto"
    assert body["parallel_tool_calls"] is False
    # Switching thinking off is the effort none, rather than the model's default of medium.
    assert body["reasoning"] == {"effort": "none"}
    assert "text" not in body
    assert "stream" not in body
    assert len(body["safety_identifier"]) == 64
    assert body["metadata"] == {"eval_item_id": "1"}
    assert body["prompt_cache_key"] == "client-key"
    assert transforms == ["dropped_logprobs"]
    plain, _ = render_request(request(), model="gpt-example", stream=True)
    assert "max_output_tokens" not in plain
    assert plain["stream"] is True
    assert "prompt_cache_key" not in plain


def test_answers_with_odd_parts_or_no_usage() -> None:
    assert normalize_usage(None) is None
    written = normalize_usage(
        {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 30, "cache_write_tokens": 90},
        }
    )
    assert written is not None
    assert (written.cached_input_tokens, written.cache_write_tokens) == (30, 70)
    cut = {"status": "incomplete", "incomplete_details": {"reason": "content_filter"}}
    assert finish_of(cut, calls=False, refused=False) == "content_filter"
    resp = parse_response(
        {
            "output": [
                "not an item",
                {"type": "reasoning", "summary": ["odd", {"text": "think"}]},
                {"type": "message", "content": ["odd", {"type": "output_text", "text": "ok"}]},
                {"type": "reasoning", "summary": []},
            ]
        },
        backend_id="openai",
        catalog_model="openai/gpt-example",
    )
    assert resp.message.text() == "ok"
    assert isinstance(resp.message.parts[0], ReasoningPart)
    assert resp.message.parts[0].text == "think"
    assert resp.usage.estimated
    assert (resp.id, resp.provider_request_id, resp.created) == ("", None, None)


def test_stream_events_the_contract_fixtures_leave_out() -> None:
    parser = ResponsesEventParser(catalog_model="openai/gpt-example")
    out: list[Any] = []
    for event in (
        {"type": "response.in_progress", "response": {"id": "resp_1"}},
        {"type": "response.created", "response": {"id": "resp_1"}},
        {"type": "response.output_item.added", "item": {"type": "message", "id": "m"}},
        {"type": "response.reasoning_summary_text.delta", "delta": "why"},
        {"type": "response.reasoning_summary_text.delta", "delta": ""},
        {"type": "response.refusal.delta", "delta": "No."},
        {"type": "response.refusal.delta", "delta": ""},
        {"type": "response.output_text.delta", "delta": ""},
        {
            "type": "response.output_item.added",
            "item": {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"},
        },
        {"type": "response.function_call_arguments.delta", "item_id": "unknown", "delta": "x"},
        {"type": "response.function_call_arguments.done", "item_id": "unknown", "arguments": "{}"},
        {"type": "response.function_call_arguments.done", "output_index": 7, "arguments": 3},
        {"type": "response.output_item.done", "item": {"type": "message"}},
        {"type": "response.incomplete", "response": {"status": "incomplete"}},
    ):
        out += parser.parse(event)
    assert isinstance(out[0], StreamStart)
    assert out[0].provider_request_id == "resp_1"
    assert [type(e) for e in out[1:]] == [ReasoningDelta, TextDelta, ToolCallDelta, Finish]
    assert out[-1].finish_reason == "content_filter"
    assert parser.done
    assert not any(isinstance(e, UsageEvent) for e in out)
    rest = ResponsesEventParser(catalog_model="m")
    rest.parse(
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "fc",
                "call_id": "c",
                "name": "f",
                "arguments": "",
            },
        }
    )
    rest.parse({"type": "response.function_call_arguments.delta", "output_index": 0, "delta": "{"})
    # Final arguments that do not continue what the deltas sent are left alone.
    assert (
        rest.parse(
            {"type": "response.function_call_arguments.done", "item_id": "fc", "arguments": "[]"}
        )
        == []
    )
    assert (
        rest.parse(
            {"type": "response.function_call_arguments.done", "item_id": "fc", "arguments": "{"}
        )
        == []
    )


def test_a_whole_answer_is_cut_at_its_first_stop_sequence() -> None:
    body = {
        "output": [
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": "Thought: add them.\nAnswer: 4"},
                    {"type": "output_text", "text": "\nObservation: done"},
                ],
            },
            {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"},
        ],
        "usage": {"input_tokens": 9, "output_tokens": 20},
    }
    cut = parse_response(
        body, backend_id="openai", catalog_model="m", stops=["\nObservation:", "Answer"]
    )
    # The earliest sequence wins, and the tool call after it never happened.
    assert cut.message.text() == "Thought: add them.\n"
    assert (cut.finish_reason, cut.stop_sequence) == ("stop", "Answer")
    assert cut.message.tool_calls == []
    assert cut.usage.output_tokens == 20
    whole = parse_response(body, backend_id="openai", catalog_model="m", stops=["never"])
    assert whole.message.text().endswith("Observation: done")
    assert (whole.finish_reason, whole.stop_sequence) == ("tool_calls", None)
    assert first_stop("abcabc", ["bc", "abc"]) == (0, "abc")


def test_a_stream_is_cut_at_a_stop_sequence_split_across_deltas() -> None:
    parser = ResponsesEventParser(catalog_model="m", stops=["\nObservation:"])
    out: list[Any] = []
    for event in (
        {"type": "response.created", "response": {"id": "r"}},
        {"type": "response.output_text.delta", "delta": "Answer: 4"},
        {"type": "response.output_text.delta", "delta": "\nObserv"},
        {"type": "response.output_text.delta", "delta": "ation: the tool said 4"},
        {
            "type": "response.output_item.added",
            "item": {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"},
        },
        {"type": "response.output_text.done", "text": "unused"},
        {
            "type": "response.completed",
            "response": {"usage": {"input_tokens": 5, "output_tokens": 9}},
        },
    ):
        out += parser.parse(event)
    assert "".join(e.text for e in out if isinstance(e, TextDelta)) == "Answer: 4"
    assert not any(isinstance(e, ToolCallDelta) for e in out)
    finish = next(e for e in out if isinstance(e, Finish))
    assert (finish.finish_reason, finish.stop_sequence) == ("stop", "\nObservation:")
    usage = next(e for e in out if isinstance(e, UsageEvent))
    assert usage.usage.output_tokens == 9
    # Without a match the held-back tail comes out when the text ends.
    plain = ResponsesEventParser(catalog_model="m", stops=["STOP"])
    shown: list[Any] = []
    for event in (
        {"type": "response.output_text.delta", "delta": "all of it"},
        {"type": "response.output_text.done"},
        {"type": "response.output_text.delta", "delta": "ST"},
        {"type": "response.completed", "response": {}},
    ):
        shown += plain.parse(event)
    assert "".join(e.text for e in shown if isinstance(e, TextDelta)) == "all of itST"
    assert next(e for e in shown if isinstance(e, Finish)).finish_reason == "stop"
