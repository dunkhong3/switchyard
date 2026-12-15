"""Trouble signals of an agent session, and when they move it to the strong model (design section 7.11, M28).

An agent session that starts on a cheap model shows when it is struggling,
and the gateway can read most of it from the conversation each request
carries, because a client sends the whole history every time. A tool result
that reports an error or a timeout, which in AgentLoop includes the world's
refusal of a forbidden or excessive call, an earlier tool call that named a
tool the request does not offer or whose arguments did not fit its schema,
a tool call made again with the same arguments, and a session that has run
far past its expected number of steps are all counted from the request
alone, so the same request always gives the same counts and a replay
escalates exactly as the original did. Requests that the client sent again
or that the gateway had to retry are the one signal that needs the
session's own memory, so the caller passes their count in.

Each app sets a threshold for each signal under `escalation`, and a signal
whose threshold is unset never escalates. When any signal reaches its
threshold, the router narrows the session to the strong model, and the
session holds it, for `hold_steps` steps or for the rest of the session,
which is the escalation's lease. This module only counts and compares, so
it has no state and does no I/O.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any, cast

import jsonschema

from switchyard.core.config import EscalationConfig
from switchyard.core.toolargs import read_tool_arguments
from switchyard.core.types import CanonicalRequest, Message, TextPart, ToolCall, ToolResultPart

# Words that open a plain-text tool result that failed, or anywhere say it timed out.
FAILED_OPENING = ("error", "exception", "traceback", "failed")
TIMED_OUT = re.compile(r"\btimed out\b|\btimeout\b", re.IGNORECASE)
FAILED_STATUSES = frozenset({"error", "failed", "failure", "timeout", "timed_out"})
# How much of a plain-text result is read, because a long document that quotes the word
# 'error' somewhere is not a failed call.
HEAD_CHARS = 200


@dataclass(frozen=True)
class Trouble:
    """What a session's conversation shows so far, counted from one request."""

    tool_errors: int = 0
    invalid_calls: int = 0
    repeated_calls: int = 0
    retries: int = 0
    steps: int = 0

    def as_dict(self) -> dict[str, int]:
        return asdict(self)

    def minus(self, baseline: dict[str, int]) -> Trouble:
        """The trouble since a baseline, such as the counts when a session's last hold ended."""
        counts = self.as_dict()
        return Trouble(**{k: max(0, v - int(baseline.get(k, 0))) for k, v in counts.items()})


@dataclass(frozen=True)
class Escalation:
    """A session's move to the strong model, which the router applies (design section 7.11).

    `model` is None when the app names no strong model, and then the router
    moves the session to the candidate with the highest predicted quality.
    `held` says the session moved on an earlier step and keeps its lease.
    """

    model: str | None
    reasons: tuple[str, ...]
    trouble: Trouble
    held: bool = False

    def as_trace(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "reasons": list(self.reasons),
            "signals": self.trouble.as_dict(),
            "held": self.held,
        }


def _result_text(part: ToolResultPart) -> str:
    return "".join(p.text for p in part.content if isinstance(p, TextPart))


def reports_error(text: str) -> bool:
    """Whether a tool result says its call failed or timed out.

    A JSON object fails when it has a non-empty `error` or `errors`, or a
    status such as 'error' or 'timeout'. Plain text fails when it opens with
    a word such as 'Error' or says, near its start, that something timed out.
    """
    stripped = text.strip()
    try:
        value: Any = json.loads(stripped)
    except ValueError:
        value = None
    if isinstance(value, dict):
        found = cast(dict[str, Any], value)
        if found.get("error") or found.get("errors"):
            return True
        return str(found.get("status", "")).strip().lower() in FAILED_STATUSES
    head = stripped[:HEAD_CHARS]
    return head.lower().startswith(FAILED_OPENING) or bool(TIMED_OUT.search(head))


def tool_results(messages: list[Message]) -> list[ToolResultPart]:
    return [p for m in messages for p in m.parts if isinstance(p, ToolResultPart)]


def tool_errors(req: CanonicalRequest) -> int:
    """Tool results that report an error or a timeout."""
    return sum(p.is_error or reports_error(_result_text(p)) for p in tool_results(req.messages))


def latest_tool_errors(req: CanonicalRequest) -> int:
    """Errors among the tool results after the last assistant message, which the next step reads."""
    last = max((i for i, m in enumerate(req.messages) if m.role == "assistant"), default=-1)
    newest = tool_results(req.messages[last + 1 :])
    return sum(p.is_error or reports_error(_result_text(p)) for p in newest)


def calls(req: CanonicalRequest) -> list[ToolCall]:
    """Every tool call the assistant made so far, in order."""
    return [c for m in req.messages if m.role == "assistant" for c in m.tool_calls]


def invalid_call(req: CanonicalRequest, call: ToolCall) -> bool:
    """Whether a call names a tool the request does not offer, or has arguments that do not fit it."""
    tool = next((t for t in req.tools if t.name == call.name), None)
    if tool is None:
        return True
    args, _ = read_tool_arguments(call.arguments)
    if args is None:
        return True
    try:
        jsonschema.validate(args, tool.parameters)
    except (jsonschema.ValidationError, jsonschema.SchemaError):
        return True
    return False


def call_key(call: ToolCall) -> str:
    """A call's name and arguments, with the arguments in one canonical form."""
    args, _ = read_tool_arguments(call.arguments)
    shown = json.dumps(args, sort_keys=True) if args is not None else call.arguments.strip()
    return f"{call.name}:{shown}"


def repeated(made: list[ToolCall]) -> int:
    """Calls made again with the same name and arguments as an earlier call."""
    seen: set[str] = set()
    again = 0
    for call in made:
        key = call_key(call)
        again += key in seen
        seen.add(key)
    return again


def trouble(req: CanonicalRequest, *, retries: int = 0) -> Trouble:
    """The trouble a request's conversation shows, with the retries the session counted."""
    made = calls(req)
    return Trouble(
        tool_errors=tool_errors(req),
        invalid_calls=sum(invalid_call(req, c) for c in made) if req.tools else 0,
        repeated_calls=repeated(made),
        retries=retries,
        steps=sum(1 for m in req.messages if m.role == "assistant"),
    )


def reasons(found: Trouble, cfg: EscalationConfig, expected_steps: int | None = None) -> list[str]:
    """Each signal that reached its threshold, such as 'tool_errors 2/2', in a fixed order."""
    out: list[str] = []
    for name in ("tool_errors", "invalid_calls", "repeated_calls", "retries"):
        limit: int | None = getattr(cfg, name)
        value: int = getattr(found, name)
        if limit is not None and value >= limit:
            out.append(f"{name} {value}/{limit}")
    if cfg.steps_factor is not None:
        expected = expected_steps or cfg.expected_steps
        longest = expected * cfg.steps_factor
        if found.steps > longest:
            out.append(f"steps {found.steps}/{longest:g}")
    return out


def repeats_earlier_call(req: CanonicalRequest, answer: list[ToolCall]) -> bool:
    """Whether an answer makes a call that the conversation already made with the same arguments."""
    earlier = {call_key(c) for c in calls(req)}
    return any(call_key(c) in earlier for c in answer)
