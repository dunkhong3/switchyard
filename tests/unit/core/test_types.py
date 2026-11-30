from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from switchyard.core.types import (
    CanonicalRequest,
    Message,
    RoutingControls,
    TextPart,
    ToolCall,
    ToolChoice,
    ToolResultPart,
    Usage,
    check_tool_pairing,
)


def _req(messages: list[Message]) -> CanonicalRequest:
    return CanonicalRequest(
        request_id="r",
        received_at=datetime(2026, 1, 1, tzinfo=UTC),
        app="a",
        key_id="k",
        inbound="openai_chat",
        requested_model="fake/small",
        messages=messages,
    )


def _call(i: str) -> ToolCall:
    return ToolCall(id=i, name="f", arguments="{}")


def _result(i: str) -> Message:
    return Message(
        role="tool", parts=[ToolResultPart(tool_call_id=i, content=[TextPart(text="ok")])]
    )


def test_usage_invariants() -> None:
    Usage(
        input_tokens=10,
        cached_input_tokens=6,
        cache_write_tokens=4,
        output_tokens=5,
        reasoning_tokens=5,
    )
    with pytest.raises(ValidationError):
        Usage(input_tokens=10, cached_input_tokens=7, cache_write_tokens=4, output_tokens=1)
    with pytest.raises(ValidationError):
        Usage(input_tokens=1, output_tokens=2, reasoning_tokens=3)
    with pytest.raises(ValidationError):
        Usage(input_tokens=-1, output_tokens=0)


def test_tool_pairing_accepts_a_valid_conversation() -> None:
    msgs = [
        Message(role="user", parts=[TextPart(text="hi")]),
        Message(role="assistant", tool_calls=[_call("a"), _call("b")]),
        _result("a"),
        _result("b"),
        Message(role="assistant", parts=[TextPart(text="done")], tool_calls=[_call("c")]),
    ]
    check_tool_pairing(msgs)
    _req(msgs)


def test_tool_result_without_a_call_is_rejected() -> None:
    with pytest.raises(ValueError, match="no earlier tool call"):
        check_tool_pairing([Message(role="user", parts=[TextPart(text="x")]), _result("zz")])


def test_unanswered_call_before_the_next_turn_is_rejected() -> None:
    msgs = [
        Message(role="assistant", tool_calls=[_call("a")]),
        Message(role="user", parts=[TextPart(text="again")]),
        Message(role="assistant", parts=[TextPart(text="hm")]),
    ]
    with pytest.raises(ValueError, match="no result"):
        check_tool_pairing(msgs)
    with pytest.raises(ValidationError):
        _req(msgs)


def test_unanswered_call_not_in_last_turn_is_rejected_at_the_end() -> None:
    msgs = [
        Message(role="assistant", tool_calls=[_call("a")]),
        Message(role="user", parts=[TextPart(text="skip it")]),
    ]
    with pytest.raises(ValueError, match="no result before the next turn"):
        check_tool_pairing(msgs)


def test_tool_choice_named_needs_a_name() -> None:
    assert ToolChoice.auto().mode == "auto"
    ToolChoice(mode="tool", name="f")
    with pytest.raises(ValidationError):
        ToolChoice(mode="tool")
    with pytest.raises(ValidationError):
        ToolChoice(mode="auto", name="f")


def test_message_text_and_controls() -> None:
    m = Message(role="user", parts=[TextPart(text="a"), TextPart(text="b")])
    assert m.text() == "ab"
    with pytest.raises(ValidationError):
        RoutingControls.model_validate({"polcy": "x"})
    with pytest.raises(ValidationError):
        RoutingControls(quality_floor=1.5)
    with pytest.raises(ValidationError):
        RoutingControls.model_validate({"tags": {str(i): "v" for i in range(9)}})
