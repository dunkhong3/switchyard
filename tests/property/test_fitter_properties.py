"""The fitter's invariants on generated conversations (an acceptance check of M9, design section 9.2)."""

from __future__ import annotations

from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from support.requests import request
from switchyard.context.estimates import with_margin
from switchyard.context.fitter import Checkpoint, fit, turn_starts
from switchyard.context.tokenizers import HeuristicCounter
from switchyard.core.types import Message, ReasoningPart, TextPart, ToolCall, ToolResultPart

COUNTER = HeuristicCounter()
words = st.text(alphabet="abcdefgh ", min_size=1, max_size=40)


@st.composite
def conversations(draw: Any) -> tuple[Any, list[Checkpoint]]:
    messages: list[Message] = []
    turns = draw(st.integers(1, 7))
    call_n = 0
    for t in range(turns):
        messages.append(
            Message(role="user", parts=[TextPart(text=draw(words) * draw(st.integers(1, 30)))])
        )
        last = t == turns - 1
        if last and draw(st.booleans()):
            break
        for _ in range(draw(st.integers(0, 2))):
            calls = [
                ToolCall(id=f"c{call_n + k}", name="f", arguments="{}")
                for k in range(draw(st.integers(1, 2)))
            ]
            call_n += len(calls)
            parts: list[Any] = [TextPart(text=draw(words))]
            if draw(st.booleans()):
                parts.insert(
                    0,
                    ReasoningPart(
                        origin_provider="anthropic", origin_model="m", text=draw(words) * 20
                    ),
                )
            messages.append(Message(role="assistant", parts=parts, tool_calls=calls))
            for call in calls:
                body = draw(words) * draw(st.integers(1, 400))
                messages.append(
                    Message(
                        role="tool",
                        parts=[ToolResultPart(tool_call_id=call.id, content=[TextPart(text=body)])],
                    )
                )
        if not last:
            messages.append(Message(role="assistant", parts=[TextPart(text=draw(words))]))
    req = request(*messages, system=draw(st.one_of(st.none(), words)))
    starts = turn_starts(req.messages)
    checkpoints: list[Checkpoint] = []
    if len(starts) > 2 and draw(st.booleans()):
        # Checkpoints cover whole turns right after the pinned first user message.
        checkpoints.append(Checkpoint(starts[0] + 1, starts[1], "summary of the first turn"))
        if len(starts) > 3:
            checkpoints.append(Checkpoint(starts[1], starts[2], "summary of the second turn"))
    return req, checkpoints


def signature(m: Message) -> tuple[str, tuple[str, ...], str]:
    first = m.parts[0] if m.parts else None
    text = first.text[:20] if isinstance(first, TextPart) else type(first).__name__
    return (m.role, tuple(c.id for c in m.tool_calls), text)


@settings(max_examples=1000, deadline=None)
@given(conversations(), st.integers(200, 20_000), st.integers(0, 2_000), st.integers(0, 3))
def test_fitting_keeps_every_invariant(case: Any, window: int, reserve: int, keep: int) -> None:
    req, checkpoints = case
    out = fit(
        req,
        count=COUNTER.count_request,
        count_text=COUNTER.count_text,
        window=window,
        reserve=reserve,
        keep_recent_turns=keep,
        checkpoints=checkpoints,
    )
    fitted = out.request
    # The system prompt and the last message are byte-identical.
    assert fitted.system == req.system
    assert fitted.messages[-1] == req.messages[-1]
    # Every tool result has its call, and every call has its result.
    calls = {c.id for m in fitted.messages for c in m.tool_calls}
    results = {
        p.tool_call_id for m in fitted.messages for p in m.parts if isinstance(p, ToolResultPart)
    }
    assert results <= calls
    assert calls <= results
    # Order is preserved, apart from summaries that replaced whole messages.
    original = [signature(m) for m in req.messages]
    kept = [
        signature(m)
        for m in fitted.messages
        if not (
            m.parts and isinstance(m.parts[0], TextPart) and m.parts[0].text.startswith("[Summary ")
        )
    ]
    it = iter(original)
    assert all(any(k[:2] == o[:2] for o in it) for k in kept)
    # A fitted request is within its budget, and every change is recorded.
    if out.fits:
        assert with_margin(out.tokens) + reserve <= window
        assert out.tokens == COUNTER.count_request(fitted)
    if fitted != req:
        assert out.transforms
    assert all(t.tokens_removed >= 0 for t in out.transforms)
