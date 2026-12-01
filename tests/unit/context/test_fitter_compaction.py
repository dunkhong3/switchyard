from __future__ import annotations

import json
from collections.abc import Sequence

import pytest

from support.requests import request, user
from switchyard.context.compaction import CompactionStore, compact, render, span_hash, will_cross
from switchyard.context.fitter import Checkpoint, apply_checkpoints, fit, recent_start, trim_text
from switchyard.context.tokenizers import HeuristicCounter
from switchyard.core.types import Message, ReasoningPart, TextPart, ToolCall, ToolResultPart

C = HeuristicCounter()


def assistant(text: str, calls: Sequence[ToolCall] = (), reasoning: str | None = None) -> Message:
    parts: list[object] = [TextPart(text=text)]
    if reasoning:
        parts.insert(
            0, ReasoningPart(origin_provider="anthropic", origin_model="m", text=reasoning)
        )
    return Message(role="assistant", parts=parts, tool_calls=list(calls))  # type: ignore[arg-type]


def result(call: str, text: str) -> Message:
    return Message(
        role="tool", parts=[ToolResultPart(tool_call_id=call, content=[TextPart(text=text)])]
    )


def run(req: object, window: int, reserve: int = 0, **kw: object):  # type: ignore[no-untyped-def]
    return fit(
        req, count=C.count_request, count_text=C.count_text, window=window, reserve=reserve, **kw
    )  # type: ignore[arg-type]


def test_a_request_that_fits_is_untouched() -> None:
    req = request(user("short"))
    out = run(req, window=10_000)
    assert out.fits
    assert out.request is req
    assert out.transforms == ()


def test_old_tool_results_are_trimmed_to_their_ends() -> None:
    big = "x" * 40_000
    req = request(
        user("task"),
        assistant("calling", [ToolCall(id="a", name="f", arguments="{}")]),
        result("a", big),
        user("next"),
        user("last"),
    )
    out = run(req, window=2_000, keep_recent_turns=1)
    assert out.fits
    assert [t.kind for t in out.transforms] == ["tool_result_trimmed"]
    trimmed = out.request.messages[2].parts[0].content[0].text  # type: ignore[union-attr]
    assert "tokens removed by switchyard" in trimmed
    assert trim_text("short", 10) == ("short", 0)


def test_old_reasoning_is_dropped_unless_it_is_needed() -> None:
    req = request(user("task"), assistant("ok", reasoning="r" * 20_000), user("next"), user("last"))
    out = run(req, window=2_000, keep_recent_turns=1)
    assert [t.kind for t in out.transforms] == ["reasoning_dropped"]
    kept = run(req, window=2_000, keep_recent_turns=1, keep_reasoning=lambda i, m: True)
    assert "reasoning_dropped" not in [t.kind for t in kept.transforms]


def test_checkpoints_replace_old_turns_when_they_are_shorter() -> None:
    req = request(
        user("task"),
        assistant("a" * 8_000),
        user("b" * 8_000),
        assistant("c" * 8_000),
        user("recent"),
        assistant("x"),
        user("last"),
    )
    checkpoints = [Checkpoint(1, 2, "first"), Checkpoint(2, 4, "second")]
    out = run(req, window=1_000, keep_recent_turns=2, checkpoints=checkpoints)
    assert out.fits
    assert [t.kind for t in out.transforms] == ["compacted"]
    texts = [m.text() for m in out.request.messages]
    assert texts[0] == "task"
    assert texts[1].startswith("[Summary 1 of the earlier conversation]")
    assert texts[2].startswith("[Summary 2")
    gap = apply_checkpoints(req.messages, [Checkpoint(2, 4, "late start")], 1, 4)
    assert gap[2] == 0


def test_whole_turns_are_dropped_last_and_may_still_not_fit() -> None:
    req = request(
        user("task"),
        assistant("a" * 4_000),
        user("b" * 4_000),
        assistant("c" * 4_000),
        user("last"),
    )
    out = run(req, window=300, keep_recent_turns=1)
    assert out.fits
    assert {t.kind for t in out.transforms} == {"turns_dropped"}
    assert [m.text() for m in out.request.messages] == ["task", "last"]
    hopeless = run(request(user("z" * 40_000)), window=100)
    assert not hopeless.fits


def test_only_the_last_message_and_its_call_are_pinned_without_recent_turns() -> None:
    msgs = [
        user("task"),
        assistant("go", [ToolCall(id="a", name="f", arguments="{}")]),
        result("a", "done"),
    ]
    assert recent_start(msgs, 0) == 1
    assert recent_start([user("x")], 0) == 0


def conversation(turns: int) -> list[Message]:
    msgs = [user("Plan the migration of the billing database.")]
    for t in range(turns):
        call = ToolCall(id=f"call{t}", name="query", arguments=json.dumps({"turn": t}))
        msgs += [
            assistant(f"Looking into step {t}.", [call]),
            result(call.id, f"rows {t}: " + "data " * 300),
            user(f"Now step {t + 1}?"),
        ]
    return msgs


async def test_twenty_turns_keep_the_prefix_up_to_the_last_checkpoint_identical() -> None:
    """An acceptance check of M9 (design section 9.3)."""
    store = CompactionStore()

    async def summarize(span: Sequence[Message]) -> str:
        return f"summary of {len(span)} messages ending with {span[-1].text()[:20]}"

    previous: list[str] | None = None
    previous_summaries = 0
    for turn in range(1, 21):
        req = request(*conversation(turn), system="You are a careful database engineer.")
        checkpoints = await compact(
            "s1",
            req.messages,
            store,
            summarize,
            window=2_000,
            count_text=C.count_text,
            compact_at=0.6,
            chunk_tokens=500,
        )
        out = run(req, window=2_000, keep_recent_turns=2, checkpoints=checkpoints)
        serialized = [
            json.dumps(m.model_dump(mode="json"), sort_keys=True) for m in out.request.messages
        ]
        summaries = sum(1 for m in out.request.messages if m.text().startswith("[Summary "))
        if previous is not None and previous_summaries:
            upto = 1 + previous_summaries
            assert serialized[:upto] == previous[:upto], turn
        previous, previous_summaries = serialized, summaries
    assert previous_summaries >= 3
    assert len(store.checkpoints("s1")) >= 3


async def test_rewritten_history_invalidates_its_checkpoints() -> None:
    store = CompactionStore()

    async def summarize(span: Sequence[Message]) -> str:
        return "s"

    msgs = conversation(6)
    await compact(
        "s2", msgs, store, summarize, window=500, count_text=C.count_text, chunk_tokens=200
    )
    assert store.checkpoints("s2")
    edited = [msgs[0], user("a different second message"), *msgs[2:]]
    assert store.valid("s2", edited) == []
    with pytest.raises(ValueError):
        store.add("s2", Checkpoint(99, 100, "gap"))
    assert (
        await compact(
            "s3", [assistant("no user turn")], store, summarize, window=10, count_text=C.count_text
        )
        == []
    )


def test_span_hashes_and_rendering_are_stable() -> None:
    msgs = conversation(1)
    assert span_hash(msgs) == span_hash(list(msgs))
    assert "query(" in render(msgs)
    assert will_cross([100, 200, 300], threshold=450)
    assert not will_cross([100, 110], threshold=450)
    assert not will_cross([100], threshold=50)


def test_images_in_old_tool_results_are_kept_while_their_text_is_trimmed() -> None:
    from switchyard.core.types import ImagePart

    image = ImagePart(source="url", data="https://example.test/chart.png")
    mixed = Message(
        role="tool",
        parts=[ToolResultPart(tool_call_id="a", content=[TextPart(text="y" * 40_000), image])],
    )
    req = request(
        user("task"),
        assistant("calling", [ToolCall(id="a", name="f", arguments="{}")]),
        mixed,
        user("last"),
    )
    out = run(req, window=4_000, keep_recent_turns=1)
    kept = out.request.messages[2].parts[0].content  # type: ignore[union-attr]
    assert kept[1] == image
    assert "tokens removed" in kept[0].text  # type: ignore[union-attr]


def test_only_checkpoints_without_gaps_are_used() -> None:
    msgs = list(conversation(4))
    used, _, n = apply_checkpoints(
        msgs, [Checkpoint(1, 4, "a"), Checkpoint(7, 10, "gap")], 1, len(msgs) - 1
    )
    assert n == 1
    assert used[1].text().startswith("[Summary 1")
    assert used[2:] == msgs[4:]
