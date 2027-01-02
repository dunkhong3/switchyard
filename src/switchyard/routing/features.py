"""What the router knows about a request, worked out once before a decision (design section 7.2).

Everything here is read from the request itself, except the token counts,
which come from each candidate's own tokenizer and calibration ratio, and
the embedding, which is computed off the event loop before the decision
starts, so building features never waits on anything.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from switchyard.core.types import (
    CanonicalRequest,
    ImagePart,
    Message,
    RoutingControls,
    ToolResultPart,
)
from switchyard.routing.embed import Vector

# The routing text keeps the first 256 tokens of the system prompt and of the
# last user message, at four characters per token, and 128 of a tool result.
SYSTEM_CHARS = 1024
USER_CHARS = 1024
TOOL_RESULT_CHARS = 512
_DIGITS = re.compile(r"\d")
_MATH = re.compile(r"[=+\-*/^<>∑∫√±×÷]")

TurnKind = Literal["user_turn", "tool_followup"]


@dataclass(frozen=True)
class Features:
    input_tokens: dict[str, int]
    max_output_tokens: int | None
    n_messages: int
    n_turns: int
    n_tool_results: int
    last_role: str
    turn_kind: TurnKind
    has_tools: bool
    n_tools: int
    tool_choice: str
    has_schema: bool
    schema_size: int
    strict_schema: bool
    has_images: bool
    reasoning_requested: bool
    prompt_family: str
    lexical: tuple[float, ...]
    routing_text: str
    sensitivity: str
    app: str
    tags: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    task: str = "other"
    task_conf: float = 0.0
    task_source: str = "none"
    session_turns: int = 0
    session_model: str | None = None
    cached_prefix: dict[str, int] = field(default_factory=lambda: dict[str, int]())
    emb: Vector | None = None

    def to_trace(self) -> dict[str, Any]:
        """The fields a trace keeps, which leave out the embedding and the text itself."""
        return {
            "task": self.task,
            "task_conf": round(self.task_conf, 4),
            "task_source": self.task_source,
            "prompt_family": self.prompt_family,
            "turn_kind": self.turn_kind,
            "input_tokens": dict(sorted(self.input_tokens.items())),
            "max_output_tokens": self.max_output_tokens,
            "n_messages": self.n_messages,
            "n_turns": self.n_turns,
            "n_tool_results": self.n_tool_results,
            "last_role": self.last_role,
            "has_tools": self.has_tools,
            "n_tools": self.n_tools,
            "tool_choice": self.tool_choice,
            "has_schema": self.has_schema,
            "schema_size": self.schema_size,
            "has_images": self.has_images,
            "reasoning_requested": self.reasoning_requested,
            "lexical": [round(x, 4) for x in self.lexical],
            "session_turns": self.session_turns,
            "session_model": self.session_model,
            "cached_prefix": dict(sorted(self.cached_prefix.items())),
            "sensitivity": self.sensitivity,
            "app": self.app,
            "tags": dict(sorted(self.tags.items())),
        }


def _text_of(message: Message) -> str:
    return message.text()


def _last_user(req: CanonicalRequest) -> Message | None:
    return next((m for m in reversed(req.messages) if m.role == "user"), None)


def turn_kind(req: CanonicalRequest) -> TurnKind:
    last = req.messages[-1] if req.messages else None
    if last is not None and any(isinstance(p, ToolResultPart) for p in last.parts):
        return "tool_followup"
    return "user_turn"


def system_text(req: CanonicalRequest) -> str:
    return "\n".join("".join(p.text for p in block.parts) for block in req.system)


def named_role(controls: RoutingControls) -> str | None:
    """The role that the app names, in the `role` control or else in a tag called `family`."""
    return controls.role or controls.tags.get("family") or None


def prompt_family(req: CanonicalRequest) -> str:
    """The role of a request, by the name that its app gives it or else as twelve hex characters
    from its system prompt, in which the digits are masked, and the names of its tools."""
    if name := named_role(req.controls):
        return name
    masked = _DIGITS.sub("0", system_text(req))
    tools = ",".join(sorted(t.name for t in req.tools))
    return hashlib.sha256(f"{masked}\n{tools}".encode()).hexdigest()[:12]


def routing_text(req: CanonicalRequest) -> str:
    """The system prompt's opening, a blank line, then the last user message or the last tool step."""
    head = system_text(req)[:SYSTEM_CHARS]
    if turn_kind(req) == "tool_followup":
        result = next(p for p in reversed(req.messages[-1].parts) if isinstance(p, ToolResultPart))
        call_name = next(
            (
                c.name
                for m in reversed(req.messages)
                for c in m.tool_calls
                if c.id == result.tool_call_id
            ),
            "tool",
        )
        body = "".join(getattr(c, "text", "") for c in result.content)[:TOOL_RESULT_CHARS]
        tail = f"{call_name}\n{body}"
    else:
        last = _last_user(req)
        tail = _text_of(last)[:USER_CHARS] if last else ""
    return f"{head}\n\n{tail}" if head else tail


def lexical(text: str) -> tuple[float, ...]:
    """Digit share, code fences, maths symbol share, question marks and log length."""
    n = max(len(text), 1)
    return (
        sum(ch.isdigit() for ch in text) / n,
        float(text.count("```")),
        len(_MATH.findall(text)) / n,
        float(text.count("?")),
        math.log1p(len(text)),
    )


def structure(features: Features) -> tuple[float, ...]:
    """What a request's shape says beside its text, which is how many tools it offers, whether
    it asks for a schema and how long that is, how many tool results it carries and how many
    messages it has, each on a log scale but the schema's presence."""
    return (
        math.log1p(features.n_tools),
        float(features.has_schema),
        math.log1p(features.schema_size),
        math.log1p(features.n_tool_results),
        math.log1p(features.n_messages),
    )


def schema_size(req: CanonicalRequest) -> int:
    fmt = req.params.response_format
    if fmt is None or fmt.json_schema is None:
        return 0
    return len(json.dumps(fmt.json_schema, separators=(",", ":")))


def extract(
    req: CanonicalRequest,
    *,
    input_tokens: dict[str, int],
    sensitivity: str,
    emb: Vector | None = None,
    role: str | None = None,
) -> Features:
    """Features of a request, without its task, which the classifier adds next. Its role is the one
    that the gateway knows it by (ADR 0056), or what its own prompt says when it is not given."""
    fmt = req.params.response_format
    text = routing_text(req)
    choice = req.params.tool_choice
    return Features(
        input_tokens=input_tokens,
        max_output_tokens=req.params.max_output_tokens,
        n_messages=len(req.messages),
        n_turns=sum(1 for m in req.messages if m.role == "user"),
        n_tool_results=sum(
            1 for m in req.messages for p in m.parts if isinstance(p, ToolResultPart)
        ),
        last_role=req.messages[-1].role if req.messages else "none",
        turn_kind=turn_kind(req),
        has_tools=bool(req.tools),
        n_tools=len(req.tools),
        tool_choice=choice.mode if choice else ("auto" if req.tools else "none"),
        has_schema=fmt is not None and fmt.type in ("json_schema", "json_object"),
        schema_size=schema_size(req),
        strict_schema=fmt is not None and fmt.type == "json_schema" and bool(fmt.strict),
        has_images=any(isinstance(p, ImagePart) for m in req.messages for p in m.parts),
        reasoning_requested=req.params.reasoning is not None
        and req.params.reasoning.wants_reasoning,
        prompt_family=role or prompt_family(req),
        lexical=lexical(text),
        routing_text=text,
        sensitivity=sensitivity,
        app=req.app,
        tags=dict(req.controls.tags),
        session_turns=sum(1 for m in req.messages if m.role == "user"),
        emb=emb,
    )
