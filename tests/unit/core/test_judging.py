"""What the judge reads of a request under 'rubric_v2' (design section 14.8)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from switchyard.core import judging
from switchyard.core.judging import judge_context, rubric
from switchyard.core.types import (
    CanonicalRequest,
    ImagePart,
    Message,
    ReasoningPart,
    SystemBlock,
    TextPart,
    ToolCall,
    ToolResultPart,
)


def request(messages: list[Message], system: str | None = None) -> CanonicalRequest:
    return CanonicalRequest(
        request_id="r",
        received_at=datetime.now(UTC),
        app="default",
        key_id="k",
        inbound="openai_chat",
        requested_model="fake/small",
        system=[SystemBlock(parts=[TextPart(text=system)])] if system else [],
        messages=messages,
    )


def test_the_judge_reads_the_instructions_then_each_call_and_its_result() -> None:
    calls = [
        ToolCall(id="c1", name="get_service", arguments='{"service": "quotes"}'),
        ToolCall(id="c2", name="get_host", arguments='{"host": "host-99"}'),
    ]
    results = [
        ToolResultPart(tool_call_id="c1", content=[TextPart(text='{"replicas": 2}')]),
        ToolResultPart(tool_call_id="c2", content=[TextPart(text="no such host")], is_error=True),
    ]
    req = request(
        [
            Message(role="user", parts=[TextPart(text="Read quotes again.")]),
            Message(role="assistant", tool_calls=calls),
            Message(role="tool", parts=list(results)),
        ],
        system="Report the count the tool returned.",
    )
    assert judge_context(req) == (
        "Instructions\nReport the count the tool returned.\n\n"
        "User\nRead quotes again.\n\n"
        'Assistant\nCalls get_service with {"service": "quotes"}\n'
        'Calls get_host with {"host": "host-99"}\n\n'
        'Result of get_service\n{"replicas": 2}\n\n'
        "Result of get_host, which failed\nno such host"
    )


def test_reasoning_is_left_out_and_an_image_is_noted() -> None:
    image = ImagePart(source="base64", media_type="image/png", data="aGk=")
    thought = ReasoningPart(origin_provider="anthropic", origin_model="m", text="secret working")
    req = request(
        [
            Message(role="user", parts=[TextPart(text="What is this."), image]),
            Message(role="assistant", parts=[thought, TextPart(text="A cat.")]),
            Message(role="user", parts=[TextPart(text="Are you sure.")]),
        ]
    )
    text = judge_context(req)
    assert text == "User\nWhat is this.\n[an image]\n\nAssistant\nA cat.\n\nUser\nAre you sure."
    assert "secret working" not in text


def test_a_long_request_keeps_its_first_message_and_its_latest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(judging, "PART_CHARS", 40)
    monkeypatch.setattr(judging, "CONTEXT_CHARS", 160)
    turns = [Message(role="user", parts=[TextPart(text=f"step {i} " + "x" * 60)]) for i in range(6)]
    text = judge_context(request(turns, system="Be brief."))
    assert text.startswith("Instructions\nBe brief.\n\nUser\nstep 0")
    assert "\n\n[4 earlier messages left out]\n\nUser\nstep 5" in text
    assert "step 1 " not in text
    assert "more characters]" in text


def test_each_rubric_reads_what_it_names() -> None:
    v1 = rubric("rubric_v1").format(question="Q", context="C", answer="A")
    v2 = rubric("rubric_v2").format(question="Q", context="C", answer="A")
    assert "User request\nQ\n" in v1
    assert "C" not in v1.replace("Correct", "")
    assert "Request\nC\n" in v2
    assert "\nQ\n" not in v2
