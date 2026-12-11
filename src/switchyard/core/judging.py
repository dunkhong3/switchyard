"""Rubrics for the LLM judge, what it reads of a request, and the parsers of its replies
(design sections 14.5 and 14.8).

The offline evals and the gateway's online audits judge with the same
versioned rubric files, and the rubric's name is part of every judgement's
record, so a grade always says which rubric gave it. The offline evals keep
'rubric_v1', which reads only the last user message. 'rubric_v2' also reads
the request's instructions and every tool call and result before the answer,
because an agent's step can only be judged against what it was told and what
its tools returned, and 'rubric_v3', which the audits and the label tool use
by default, also reads the tools the request offered and the format it asked
for, and shortens a long request in its middle rather than at its oldest
text, keeping its tool calls and results longest. A reply that holds no
verdict in the expected form gives None, never a guess.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

from switchyard.core import jsonio
from switchyard.core.types import (
    CanonicalRequest,
    ImagePart,
    Message,
    ResponseFormat,
    TextPart,
    ToolResultPart,
    ToolSpec,
)

RUBRICS = Path(__file__).parent / "rubrics"
# What 'rubric_v2' and 'rubric_v3' read of a request is bounded, so a long tool result or a long conversation
# cannot make a grade dear, which keeps each message to PART_CHARS characters and the whole to
# CONTEXT_CHARS, a bound that the instructions, the first message and the latest one always fit.
PART_CHARS = 6_000
CONTEXT_CHARS = 24_000


def rubric(name: str) -> str:
    return (RUBRICS / f"{name}.md").read_text()


def clip(text: str, limit: int) -> str:
    """The text, or its first `limit` characters and a note of how many more there were."""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n[... {len(text) - limit:,} more characters]"


def _block(message: Message, names: Mapping[str, str]) -> str:
    """One message as the judge reads it, headed by who wrote it and with the tool calls it
    makes, followed by what each call returned when it is a tool's message. Reasoning is left
    out, because it is the model's own working rather than part of what it was asked."""
    pieces: list[str] = []
    lines = ["".join(p.text for p in message.parts if isinstance(p, TextPart))]
    lines += ["[an image]" for p in message.parts if isinstance(p, ImagePart)]
    lines += [f"Calls {call.name} with {call.arguments}" for call in message.tool_calls]
    lines = [line for line in lines if line.strip()]
    if lines:
        pieces.append(f"{message.role.capitalize()}\n" + "\n".join(lines))
    for part in message.parts:
        if isinstance(part, ToolResultPart):
            body = "".join(c.text for c in part.content if isinstance(c, TextPart))
            failed = ", which failed" if part.is_error else ""
            name = names.get(part.tool_call_id, "a tool call")
            pieces.append(f"Result of {name}{failed}\n{body}")
    return clip("\n\n".join(pieces), PART_CHARS)


def _tools(tools: list[ToolSpec]) -> str:
    """The tools a request offered, each with what it does and the arguments it takes."""
    lines = [
        t.name
        + (f": {t.description}" if t.description else "")
        + f"\nArguments {jsonio.dumps(t.parameters).decode()}"
        for t in tools
    ]
    return clip("Tools\n" + "\n".join(lines), PART_CHARS)


def _format(response_format: ResponseFormat | None) -> str | None:
    """The format a request asked its answer to take, unless that is plain text."""
    if response_format is None or response_format.type == "text":
        return None
    if response_format.json_schema is None:
        return "Response format\nA JSON object"
    named = f" named {response_format.name}" if response_format.name else ""
    schema = jsonio.dumps(response_format.json_schema).decode()
    return clip(f"Response format\nJSON that fits the schema{named}\n{schema}", PART_CHARS)


def _shorten(blocks: list[tuple[str, bool]], fixed: int) -> list[str]:
    """Blocks that fit in CONTEXT_CHARS beside `fixed` characters, leaving out middle blocks,
    those without tool calls or results first and the oldest first, and noting each gap."""
    kept = [True] * len(blocks)

    def size() -> int:
        return fixed + sum(len(b) + 2 for (b, _), keep in zip(blocks, kept, strict=True) if keep)

    for tools_too in (False, True):
        for i in range(1, len(blocks) - 1):
            if size() <= CONTEXT_CHARS:
                break
            if kept[i] and (tools_too or not blocks[i][1]):
                kept[i] = False
    out: list[str] = []
    gap = 0
    for (block, _), keep in zip(blocks, kept, strict=True):
        if not keep:
            gap += 1
            continue
        if gap:
            out.append(f"[{gap} earlier message{'s' if gap > 1 else ''} left out]")
            gap = 0
        out.append(block)
    return out


def judge_context(req: CanonicalRequest, version: str = "rubric_v2") -> str:
    """The request as a rubric has the judge read it, which is its instructions and then every
    message before the answer, with each tool call and what it returned. 'rubric_v2' leaves out
    the oldest messages after the first when the whole is too long, with a note of how many,
    because the first holds the task and the latest hold what the answer rests on. 'rubric_v3'
    also reads the tools the request offered and the format it asked for, and leaves out the
    middle messages that hold no tool call or result before any that do, because what the
    tools returned is what an agent's answer has to agree with."""
    names = {call.id: call.name for m in req.messages for call in m.tool_calls}
    instructions = "\n\n".join(p.text for b in req.system for p in b.parts if p.text.strip())
    head = [f"Instructions\n{clip(instructions, PART_CHARS)}"] if instructions else []
    if version == "rubric_v3":
        head += [_tools(req.tools)] if req.tools else []
        head += [f] if (f := _format(req.params.response_format)) else []
        found = [(_block(m, names), bool(m.tool_calls) or m.role == "tool") for m in req.messages]
        blocks = _shorten([(b, tools) for b, tools in found if b], sum(len(h) + 2 for h in head))
        return "\n\n".join(head + blocks)
    plain = [b for b in (_block(m, names) for m in req.messages) if b]
    left_out = 0
    while len(plain) > 2 and sum(len(b) + 2 for b in head + plain) > CONTEXT_CHARS:
        del plain[1]
        left_out += 1
    if left_out:
        plain.insert(1, f"[{left_out} earlier message{'s' if left_out > 1 else ''} left out]")
    return "\n\n".join(head + plain)


def verdict(text: str) -> str | None:
    """A pairwise verdict, which is 'A', 'B' or 'TIE', from the last one the reply names."""
    found = re.findall(r"\[\[(A|B|TIE)\]\]", text.upper())
    if found:
        return found[-1]
    bare = text.strip().upper()
    return bare if bare in ("A", "B", "TIE") else None


def grade(text: str) -> int | None:
    """A single answer's grade from 1 to 10, from the last one the reply names in double brackets."""
    found = re.findall(r"\[\[(\d{1,2})\]\]", text)
    if not found:
        return None
    value = int(found[-1])
    return value if 1 <= value <= 10 else None
