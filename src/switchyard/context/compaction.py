"""Compaction checkpoints, which summarize old history without breaking prompt caching (design section 9.3).

A checkpoint summarizes a span of a session's messages and never changes
once made, and new checkpoints only ever follow the last one, so prompts
are built as [system][first user message][summary 1]...[summary k][recent
turns] and their prefix up to the last summary is identical from turn to
turn, which keeps it in the provider's prompt cache. Spans are cut at turn
boundaries, so a tool call and its result are always summarized together,
and each checkpoint keeps a hash of the messages it covers, so a client
that rewrites history never gets a summary of something it no longer says.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field

from switchyard.context.fitter import Checkpoint, recent_start, turn_starts
from switchyard.core.types import Message

PROMPT_VERSION = "compact-v1"
PROMPT = (
    "Summarize this part of a conversation for the assistant that continues it. Keep every fact, "
    "number, name, decision, open task and the key values of tool results, and drop only "
    "repetition and pleasantries. Use at most {limit} tokens.\n\n{conversation}"
)
Summarize = Callable[[Sequence[Message]], Awaitable[str]]
TextCounter = Callable[[str], int]


def span_hash(messages: Sequence[Message]) -> str:
    """A stable hash of messages, with sorted keys and fixed separators so it never varies by run."""
    payload = json.dumps(
        [m.model_dump(mode="json") for m in messages], sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def render(messages: Sequence[Message]) -> str:
    """The span as plain text for the compactor, one line per message."""
    lines: list[str] = []
    for m in messages:
        text = m.text()
        calls = "; ".join(f"{c.name}({c.arguments})" for c in m.tool_calls)
        results = " ".join(
            getattr(c, "text", "") for p in m.parts for c in getattr(p, "content", [])
        )
        lines.append(f"{m.role}: {' '.join(x for x in (text, calls, results) if x)}")
    return "\n".join(lines)


@dataclass
class CompactionStore:
    """Checkpoints per session in order, which only ever grow at the end, except when a
    client rewrites the history they cover and they start over."""

    by_session: dict[str, list[Checkpoint]] = field(
        default_factory=lambda: dict[str, list[Checkpoint]]()
    )
    # The sessions whose checkpoints changed since the gateway last saved them.
    dirty: set[str] = field(default_factory=lambda: set[str]())

    def checkpoints(self, session: str) -> list[Checkpoint]:
        return list(self.by_session.get(session, []))

    def add(self, session: str, checkpoint: Checkpoint) -> None:
        current = self.by_session.setdefault(session, [])
        if current and checkpoint.start != current[-1].end:
            raise ValueError("a checkpoint must start where the last one ended")
        current.append(checkpoint)
        self.dirty.add(session)

    def replace(self, session: str, checkpoints: list[Checkpoint]) -> None:
        self.by_session[session] = list(checkpoints)
        self.dirty.add(session)

    def valid(self, session: str, messages: Sequence[Message]) -> list[Checkpoint]:
        """The leading checkpoints whose spans the request still has, word for word."""
        out: list[Checkpoint] = []
        for c in self.checkpoints(session):
            if c.end > len(messages) or span_hash(messages[c.start : c.end]) != c.span_hash:
                break
            out.append(c)
        return out


def next_chunk(
    messages: Sequence[Message], start: int, limit: int, chunk_tokens: int, count_text: TextCounter
) -> int:
    """The end of the next span, at a turn boundary before `limit`, holding about `chunk_tokens` tokens."""
    boundaries = [s for s in turn_starts(messages) if start < s <= limit] or [limit]
    end = boundaries[0]
    for b in boundaries:
        end = b
        if count_text(render(messages[start:b])) >= chunk_tokens:
            break
    return end


async def compact(
    session: str,
    messages: Sequence[Message],
    store: CompactionStore,
    summarize: Summarize,
    *,
    window: int,
    count_text: TextCounter,
    compact_at: float = 0.6,
    chunk_tokens: int = 8_192,
    keep_recent_turns: int = 2,
) -> list[Checkpoint]:
    """Add checkpoints until the history after the last one is under `compact_at` of the window."""
    starts = turn_starts(messages)
    if not starts:
        return []
    pinned_end = starts[0] + 1
    valid = store.valid(session, messages)
    if len(valid) != len(store.checkpoints(session)):
        # The client rewrote history the old checkpoints covered, so they no
        # longer describe this conversation and a fresh run starts over.
        store.replace(session, valid)
    covered = valid[-1].end if valid else pinned_end
    recent = recent_start(messages, keep_recent_turns)
    while covered < recent and count_text(render(messages[covered:recent])) > compact_at * window:
        end = next_chunk(messages, covered, recent, chunk_tokens, count_text)
        if end <= covered:
            break
        span = messages[covered:end]
        store.add(session, Checkpoint(covered, end, await summarize(span), span_hash(span)))
        covered = end
    return store.checkpoints(session)


def will_cross(history_tokens: Sequence[int], threshold: float, turns_ahead: int = 2) -> bool:
    """Whether the session's growth predicts crossing the threshold within a couple of turns,
    which is when compaction runs in the background ahead of time."""
    if len(history_tokens) < 2:
        return False
    growth = (history_tokens[-1] - history_tokens[0]) / (len(history_tokens) - 1)
    return history_tokens[-1] + turns_ahead * max(0.0, growth) > threshold
