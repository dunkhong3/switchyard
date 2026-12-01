"""Fitting a request into a model's window when it is too long (design section 9.2).

Fitting runs only for a candidate whose window cannot hold the prompt plus
its output reserve, and only for apps that allow transforms. Its steps run
in order and stop as soon as the prompt fits, which are trimming old tool
results, dropping old reasoning, replacing the oldest history with
compaction checkpoints, and dropping whole old turns. The system prompt,
the first user message and the last few turns are pinned and never change,
a tool call never loses its result, order is kept, and every change is
recorded with what it removed.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from switchyard.context.estimates import with_margin
from switchyard.core.types import (
    CanonicalRequest,
    ImagePart,
    Message,
    ReasoningPart,
    TextPart,
    ToolResultPart,
)

KEEP_TOKENS = 256
MARKER = "[... {n} tokens removed by switchyard ...]"
Counter = Callable[[CanonicalRequest], int]
TextCounter = Callable[[str], int]


@dataclass(frozen=True)
class Transform:
    kind: str
    span: tuple[int, int]
    tokens_removed: int


@dataclass(frozen=True)
class Checkpoint:
    """A summary of messages [start, end) of a session's history, which never changes once made."""

    start: int
    end: int
    summary: str
    span_hash: str = ""


@dataclass(frozen=True)
class FitResult:
    request: CanonicalRequest
    tokens: int
    transforms: tuple[Transform, ...]
    fits: bool


def turn_starts(messages: Sequence[Message]) -> list[int]:
    """Indexes of the messages that open a turn, which are the user messages."""
    return [i for i, m in enumerate(messages) if m.role == "user"]


def recent_start(messages: Sequence[Message], keep_recent_turns: int) -> int:
    """The first message of the pinned recent turns, which always include the last message."""
    starts = turn_starts(messages)
    if keep_recent_turns > 0 and starts:
        return starts[-keep_recent_turns] if len(starts) >= keep_recent_turns else starts[0]
    # Only the last message is pinned, together with the call that a final
    # tool result answers, so a result never loses its call.
    start = max(0, len(messages) - 1)
    while start > 0 and messages[start].role == "tool":
        start -= 1
    return start


def _fits(count: int, window: int, reserve: int) -> bool:
    return with_margin(count) + reserve <= window


def trim_text(text: str, tokens: int, keep: int = KEEP_TOKENS) -> tuple[str, int]:
    """The text's first and last `keep` tokens around a marker, cut by characters in proportion."""
    if tokens <= 2 * keep:
        return text, 0
    per_token = len(text) / tokens
    head = text[: math.floor(keep * per_token)]
    tail = text[len(text) - math.floor(keep * per_token) :]
    removed = tokens - 2 * keep
    return f"{head}{MARKER.format(n=removed)}{tail}", removed


def _trim_results(
    messages: list[Message], before: int, count_text: TextCounter
) -> tuple[list[Message], list[Transform]]:
    out = list(messages)
    transforms: list[Transform] = []
    for i in range(before):
        message = out[i]
        parts = list(message.parts)
        changed = False
        for p, part in enumerate(parts):
            if not isinstance(part, ToolResultPart):
                continue
            content: list[TextPart | ImagePart] = []
            for inner in part.content:
                if isinstance(inner, TextPart):
                    text, removed = trim_text(inner.text, count_text(inner.text))
                    if removed:
                        transforms.append(Transform("tool_result_trimmed", (i, i + 1), removed))
                        inner = inner.model_copy(update={"text": text})
                        changed = True
                content.append(inner)
            parts[p] = part.model_copy(update={"content": content})
        if changed:
            out[i] = message.model_copy(update={"parts": parts})
    return out, transforms


def _drop_reasoning(
    messages: list[Message],
    before: int,
    keep: Callable[[int, Message], bool],
    count_text: TextCounter,
) -> tuple[list[Message], list[Transform]]:
    out = list(messages)
    transforms: list[Transform] = []
    for i in range(before):
        message = out[i]
        if keep(i, message):
            continue
        dropped = [p for p in message.parts if isinstance(p, ReasoningPart)]
        if not dropped:
            continue
        removed = sum(count_text(p.text or "") for p in dropped)
        out[i] = message.model_copy(
            update={"parts": [p for p in message.parts if not isinstance(p, ReasoningPart)]}
        )
        transforms.append(Transform("reasoning_dropped", (i, i + 1), removed))
    return out, transforms


def _keep_none(index: int, message: Message) -> bool:
    return False


def summary_message(index: int, checkpoint: Checkpoint) -> Message:
    return Message(
        role="user",
        parts=[
            TextPart(
                text=f"[Summary {index + 1} of the earlier conversation]\n{checkpoint.summary}"
            )
        ],
    )


def apply_checkpoints(
    messages: Sequence[Message], checkpoints: Sequence[Checkpoint], pinned_end: int, recent: int
) -> tuple[list[Message], list[Transform], int]:
    """Replace the history the checkpoints cover with their summaries, keeping pinned and recent messages.

    Checkpoints must cover consecutive spans that start right after the pinned
    opening, and only those that end before the recent turns are used, so
    the result is [pinned][summary 1]...[summary k][rest], whose prefix up to
    the last summary is the same on every turn.
    """
    used = [c for c in checkpoints if c.end <= recent]
    if not used or used[0].start != pinned_end:
        return list(messages), [], 0
    covered_end = pinned_end
    chosen: list[Checkpoint] = []
    for c in used:
        if c.start != covered_end:
            break
        chosen.append(c)
        covered_end = c.end
    out = (
        list(messages[:pinned_end])
        + [summary_message(i, c) for i, c in enumerate(chosen)]
        + list(messages[covered_end:])
    )
    return out, [Transform("compacted", (pinned_end, covered_end), 0)], len(chosen)


def _drop_turns(
    messages: list[Message], first: int, recent: int
) -> tuple[list[Message], Transform] | None:
    """Drop the oldest unpinned whole turn, or what follows the pinned first user message in its turn."""
    if first >= recent:
        return None
    starts = [s for s in turn_starts(messages) if first < s < recent]
    end = starts[0] if starts else recent
    return messages[:first] + messages[end:], Transform("turns_dropped", (first, end), 0)


def fit(
    req: CanonicalRequest,
    *,
    count: Counter,
    count_text: TextCounter,
    window: int,
    reserve: int,
    keep_recent_turns: int = 2,
    pin_first_user: bool = True,
    checkpoints: Sequence[Checkpoint] = (),
    keep_reasoning: Callable[[int, Message], bool] | None = None,
) -> FitResult:
    """Fit a request into `window` minus `reserve`, or say it cannot be done."""
    tokens = count(req)
    if _fits(tokens, window, reserve):
        return FitResult(req, tokens, (), True)
    messages = list(req.messages)
    starts = turn_starts(messages)
    pinned_end = starts[0] + 1 if pin_first_user and starts else 0
    recent = max(recent_start(messages, keep_recent_turns), pinned_end)
    transforms: list[Transform] = []

    def current(msgs: list[Message]) -> tuple[CanonicalRequest, int]:
        candidate = req.model_copy(update={"messages": msgs})
        return candidate, count(candidate)

    messages, done = _trim_results(messages, recent, count_text)
    transforms += done
    candidate, tokens = current(messages)
    if _fits(tokens, window, reserve):
        return FitResult(candidate, tokens, tuple(transforms), True)
    keep = keep_reasoning or _keep_none
    messages, done = _drop_reasoning(messages, recent, keep, count_text)
    transforms += done
    candidate, tokens = current(messages)
    if _fits(tokens, window, reserve):
        return FitResult(candidate, tokens, tuple(transforms), True)
    compacted, done, n = apply_checkpoints(messages, checkpoints, pinned_end, recent)
    shorter, after = current(compacted)
    if n and after < tokens:
        # Summaries are used only when they shorten the prompt.
        messages = compacted
        recent = recent - (done[0].span[1] - done[0].span[0]) + n
        pinned_end += n
        transforms.append(Transform("compacted", done[0].span, tokens - after))
        candidate, tokens = shorter, after
        if _fits(tokens, window, reserve):
            return FitResult(candidate, tokens, tuple(transforms), True)
    while True:
        dropped = _drop_turns(messages, pinned_end, recent)
        if dropped is None:
            break
        messages, transform = dropped
        recent -= transform.span[1] - transform.span[0]
        candidate, after = current(messages)
        transforms.append(Transform(transform.kind, transform.span, tokens - after))
        tokens = after
        if _fits(tokens, window, reserve):
            return FitResult(candidate, tokens, tuple(transforms), True)
    return FitResult(candidate, tokens, tuple(transforms), False)
