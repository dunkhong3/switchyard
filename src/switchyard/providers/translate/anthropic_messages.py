"""Translation between Anthropic Messages requests and the canonical request.

`parse_request` reads a client's body into a `CanonicalRequest`, answering
400 with the parameter's name for anything we cannot serve. `render_request`
writes a canonical request out again, either as the inbound body for the
round-trip tests or, with `upstream` set, for the Anthropic API itself, which
since API version 2026-10-21 refuses sampling parameters, and whose current
models refuse forced tool use and thinking budgets (see `LOSSY.md`).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, cast

from pydantic import ValidationError

from switchyard.core.errors import Infeasible, InvalidRequestError
from switchyard.core.toolargs import read_tool_arguments
from switchyard.core.types import (
    CacheHints,
    CanonicalRequest,
    GenerationParams,
    ImagePart,
    Message,
    ModelCapabilities,
    Part,
    ReasoningConfig,
    ReasoningPart,
    ResponseFormat,
    SystemBlock,
    TextPart,
    ToolCall,
    ToolChoice,
    ToolResultPart,
    ToolSpec,
)
from switchyard.providers.translate.openai_chat import parse_controls
from switchyard.providers.translate.reasoning import BUDGET_FOR_EFFORT, effort_for_budget

ACCEPTED_PARAMS = frozenset(
    {
        "model",
        "max_tokens",
        "messages",
        "system",
        "tools",
        "tool_choice",
        "stop_sequences",
        "temperature",
        "top_p",
        "top_k",
        "stream",
        "thinking",
        "metadata",
        "cache_control",
        "output_config",
        "switchyard",
    }
)
JSON_TOOL = "emit_result"
SY_SIGNATURE = "sy:"

Json = dict[str, Any]


def _bad(message: str, param: str) -> InvalidRequestError:
    return InvalidRequestError(message, param=param)


def _dict(value: Any, param: str) -> Json:
    if not isinstance(value, dict):
        raise _bad(f"{param} must be an object", param)
    return cast(Json, value)


def _list(value: Any, param: str) -> list[Any]:
    if not isinstance(value, list):
        raise _bad(f"{param} must be an array", param)
    return cast(list[Any], value)


def _cache(block: Json) -> dict[str, Any]:
    control = block.get("cache_control")
    if not isinstance(control, dict):
        return {}
    ttl = cast(Json, control).get("ttl")
    return {"cache_breakpoint": True, "cache_ttl": ttl if isinstance(ttl, str) else None}


def _text(block: Json, param: str) -> TextPart:
    if not isinstance(block.get("text"), str):
        raise _bad("text blocks need a text string", f"{param}.text")
    return TextPart(text=block["text"], **_cache(block))


def _image(block: Json, param: str) -> ImagePart:
    source = _dict(block.get("source"), f"{param}.source")
    kind = source.get("type")
    if kind == "base64":
        return ImagePart(
            source="base64", media_type=source.get("media_type"), data=str(source.get("data", ""))
        )
    if kind == "url":
        return ImagePart(source="url", data=str(source.get("url", "")))
    raise _bad(f"image source type {kind!r} is not supported", f"{param}.source.type")


def origin_of_signature(signature: str | None) -> tuple[str, str]:
    """Read the producing provider and model out of a thinking signature we wrote ourselves."""
    if signature and signature.startswith(SY_SIGNATURE):
        parts = signature[len(SY_SIGNATURE) :].split(":", 2)
        if len(parts) == 3:
            return parts[0], parts[1]
    return "anthropic", ""


def _system_parts(raw: Any, param: str) -> list[TextPart]:
    if isinstance(raw, str):
        return [TextPart(text=raw)]
    parts: list[TextPart] = []
    for i, item in enumerate(_list(raw, param)):
        block = _dict(item, f"{param}[{i}]")
        if block.get("type") != "text":
            raise _bad("system blocks must be text", f"{param}[{i}].type")
        parts.append(_text(block, f"{param}[{i}]"))
    return parts


def _user(blocks: list[Any], param: str) -> list[Message]:
    out: list[Message] = []
    rest: list[Part] = []
    for i, item in enumerate(blocks):
        block = _dict(item, f"{param}[{i}]")
        kind = block.get("type")
        if kind == "tool_result":
            if rest:
                raise _bad("tool_result blocks must come before other content", f"{param}[{i}]")
            content = block.get("content", "")
            if isinstance(content, str):
                inner: list[TextPart | ImagePart] = [TextPart(text=content)] if content else []
            else:
                inner = []
                for j, sub in enumerate(_list(content, f"{param}[{i}].content")):
                    sub_block = _dict(sub, f"{param}[{i}].content[{j}]")
                    if sub_block.get("type") == "image":
                        inner.append(_image(sub_block, f"{param}[{i}].content[{j}]"))
                    else:
                        inner.append(_text(sub_block, f"{param}[{i}].content[{j}]"))
            result = ToolResultPart(
                tool_call_id=str(block.get("tool_use_id", "")),
                content=inner,
                is_error=bool(block.get("is_error", False)),
                cache_breakpoint=bool(_cache(block)),
            )
            out.append(Message(role="tool", parts=[result]))
        elif kind == "text":
            rest.append(_text(block, f"{param}[{i}]"))
        elif kind == "image":
            rest.append(_image(block, f"{param}[{i}]"))
        else:
            raise _bad(f"content block type {kind!r} is not supported here", f"{param}[{i}].type")
    if rest:
        out.append(Message(role="user", parts=rest))
    return out


def _assistant(blocks: list[Any], param: str) -> Message:
    parts: list[Part] = []
    calls: list[ToolCall] = []
    for i, item in enumerate(blocks):
        block = _dict(item, f"{param}[{i}]")
        kind = block.get("type")
        if kind == "text":
            parts.append(_text(block, f"{param}[{i}]"))
        elif kind == "tool_use":
            arguments = json.dumps(
                block.get("input", {}), separators=(",", ":"), ensure_ascii=False
            )
            calls.append(
                ToolCall(
                    id=str(block.get("id", "")),
                    name=str(block.get("name", "")),
                    arguments=arguments,
                )
            )
        elif kind == "thinking":
            signature = block.get("signature")
            provider, model = origin_of_signature(signature if isinstance(signature, str) else None)
            opaque = {"signature": signature} if signature is not None else None
            parts.append(
                ReasoningPart(
                    origin_provider=provider,
                    origin_model=model,
                    text=str(block.get("thinking", "")),
                    opaque=opaque,
                )
            )
        elif kind == "redacted_thinking":
            parts.append(
                ReasoningPart(
                    origin_provider="anthropic",
                    origin_model="",
                    opaque={"redacted": block.get("data", "")},
                )
            )
        else:
            raise _bad(f"content block type {kind!r} is not supported here", f"{param}[{i}].type")
    return Message(role="assistant", parts=parts, tool_calls=calls)


def parse_messages(raw: Any) -> list[Message]:
    messages: list[Message] = []
    for i, item in enumerate(_list(raw, "messages")):
        param = f"messages[{i}]"
        m = _dict(item, param)
        role = m.get("role")
        content = m.get("content", "")
        if role == "user":
            blocks = (
                [{"type": "text", "text": content}]
                if isinstance(content, str)
                else _list(content, f"{param}.content")
            )
            messages.extend(_user(blocks, f"{param}.content"))
        elif role == "assistant":
            blocks = (
                [{"type": "text", "text": content}]
                if isinstance(content, str)
                else _list(content, f"{param}.content")
            )
            messages.append(_assistant(blocks, f"{param}.content"))
        elif role == "system":
            messages.append(
                Message(role="system", parts=list[Part](_system_parts(content, f"{param}.content")))
            )
        else:
            raise _bad(f"unknown role {role!r}", f"{param}.role")
    return messages


def _tools(raw: Any) -> list[ToolSpec]:
    specs: list[ToolSpec] = []
    for i, item in enumerate(_list(raw, "tools")):
        tool = _dict(item, f"tools[{i}]")
        if tool.get("type", "custom") != "custom":
            raise _bad(f"tool type {tool.get('type')!r} is not supported", f"tools[{i}].type")
        specs.append(
            ToolSpec(
                name=str(tool.get("name", "")),
                description=str(tool.get("description") or ""),
                parameters=_dict(
                    tool.get("input_schema", {"type": "object"}), f"tools[{i}].input_schema"
                ),
                strict=bool(tool.get("strict", False)),
                cache_breakpoint=bool(_cache(tool)),
            )
        )
    return specs


def _tool_choice(raw: Any) -> tuple[ToolChoice, bool | None]:
    choice = _dict(raw, "tool_choice")
    kind = choice.get("type")
    disable = choice.get("disable_parallel_tool_use")
    modes = {"auto": "auto", "any": "required", "none": "none", "tool": "tool"}
    if kind not in modes:
        raise _bad(f"tool_choice type {kind!r} is not supported", "tool_choice.type")
    mode = modes[str(kind)]
    tc = ToolChoice(
        mode=mode,  # type: ignore[arg-type]
        name=str(choice["name"]) if mode == "tool" else None,
        disable_parallel=bool(disable) if disable is not None else None,
    )
    return tc, (not disable) if disable is not None else None


def _thinking(raw: Any, effort: str | None) -> ReasoningConfig | None:
    if raw is None:
        return ReasoningConfig(effort=effort, kind="effort") if effort else None
    thinking = _dict(raw, "thinking")
    kind = thinking.get("type")
    if kind not in ("enabled", "adaptive", "disabled", "between_tools"):
        raise _bad(f"thinking type {kind!r} is not supported", "thinking.type")
    budget = thinking.get("budget_tokens")
    display = thinking.get("display")
    return ReasoningConfig(
        kind=kind,
        budget_tokens=int(budget) if isinstance(budget, int) else None,
        effort=effort,
        display=display if isinstance(display, str) else None,
    )


def parse_request(
    body: Mapping[str, Any],
    *,
    request_id: str,
    received_at: datetime,
    app: str = "default",
    key_id: str = "",
    strict: bool = True,
) -> CanonicalRequest:
    """Parse an Anthropic Messages body; `strict` rejects parameters we cannot serve."""
    if strict:
        for key in body:
            if key not in ACCEPTED_PARAMS:
                raise _bad(f"parameter {key!r} is not supported", key)
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise _bad("model is required", "model")
    if not isinstance(body.get("max_tokens"), int):
        raise _bad("max_tokens is required", "max_tokens")
    output_config = _dict(body.get("output_config") or {}, "output_config")
    for key in output_config:
        if key not in ("effort", "format"):
            raise _bad(f"output_config.{key} is not supported", f"output_config.{key}")
    fmt_raw = output_config.get("format")
    response_format = None
    if fmt_raw is not None:
        fmt = _dict(fmt_raw, "output_config.format")
        if fmt.get("type") != "json_schema":
            raise _bad("output_config.format type must be json_schema", "output_config.format.type")
        response_format = ResponseFormat(
            type="json_schema", schema=_dict(fmt.get("schema", {}), "output_config.format.schema")
        )
    metadata = _dict(body.get("metadata") or {}, "metadata")
    for key in metadata:
        if key != "user_id":
            raise _bad(f"metadata.{key} is not supported", f"metadata.{key}")
    effort = output_config.get("effort")
    tool_choice, parallel = (
        (None, None) if body.get("tool_choice") is None else _tool_choice(body["tool_choice"])
    )
    top_cache = body.get("cache_control")
    try:
        params = GenerationParams(
            max_output_tokens=int(body["max_tokens"]),
            temperature=body.get("temperature"),
            top_p=body.get("top_p"),
            top_k=body.get("top_k"),
            stop=[str(s) for s in _list(body.get("stop_sequences") or [], "stop_sequences")],
            tool_choice=tool_choice,
            parallel_tool_calls=parallel,
            response_format=response_format,
            reasoning=_thinking(body.get("thinking"), effort if isinstance(effort, str) else None),
        )
        return CanonicalRequest(
            request_id=request_id,
            received_at=received_at,
            app=app,
            key_id=key_id,
            inbound="anthropic_messages",
            requested_model=model,
            system=[SystemBlock(role="system", parts=_system_parts(body["system"], "system"))]
            if body.get("system")
            else [],
            messages=parse_messages(body.get("messages", [])),
            tools=_tools(body["tools"]) if body.get("tools") else [],
            params=params,
            stream=bool(body.get("stream", False)),
            stream_include_usage=True,
            controls=parse_controls(body.get("switchyard")),
            cache_hints=CacheHints(
                top_level_cache_control=_dict(top_cache, "cache_control")
                if top_cache is not None
                else None
            ),
            user=str(metadata["user_id"]) if "user_id" in metadata else None,
        )
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(p) for p in first["loc"])
        raise _bad(f"{loc}: {first['msg']}", loc or "messages") from exc
    except ValueError as exc:
        raise _bad(str(exc), "messages") from exc


# Rendering out of the canonical form.


@dataclass
class RenderOptions:
    """How to render, for the client's own format or for the Anthropic API upstream."""

    upstream: bool = False
    capabilities: ModelCapabilities = field(default_factory=ModelCapabilities)
    max_tokens: int | None = None
    include_controls: bool = False
    top_level_cache: Json | None = None


def _cache_control(ttl: str | None) -> Json:
    return {"type": "ephemeral", **({"ttl": ttl} if ttl else {})}


def _render_text(part: TextPart) -> Json:
    out: Json = {"type": "text", "text": part.text}
    if part.cache_breakpoint:
        out["cache_control"] = _cache_control(part.cache_ttl)
    return out


def _render_image(part: ImagePart) -> Json:
    if part.source == "url":
        return {"type": "image", "source": {"type": "url", "url": part.data}}
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": part.media_type, "data": part.data},
    }


def signature_for(part: ReasoningPart) -> str:
    """The signature an Anthropic client sees, which for reasoning from elsewhere encodes its origin."""
    opaque = part.opaque or {}
    if part.origin_provider == "anthropic" and isinstance(opaque.get("signature"), str):
        return str(opaque["signature"])
    digest = hashlib.sha256((part.text or "").encode()).hexdigest()[:16]
    return f"{SY_SIGNATURE}{part.origin_provider}:{part.origin_model}:{digest}"


def _render_reasoning(part: ReasoningPart) -> Json:
    opaque = part.opaque or {}
    if "redacted" in opaque:
        return {"type": "redacted_thinking", "data": opaque["redacted"]}
    return {"type": "thinking", "thinking": part.text or "", "signature": signature_for(part)}


def _content(parts: list[Json]) -> str | list[Json]:
    if len(parts) == 1 and parts[0].get("type") == "text" and "cache_control" not in parts[0]:
        return str(parts[0]["text"])
    return parts


def _tool_input(call: ToolCall, transforms: list[str]) -> Any:
    value, repaired = read_tool_arguments(call.arguments)
    if value is None:
        raise Infeasible(
            "earlier tool arguments are not a JSON object", reason="tool_args_unparseable"
        )
    if repaired:
        transforms.append("tool_args_repaired")
    return value


def _render_messages(
    req: CanonicalRequest, opts: RenderOptions, transforms: list[str]
) -> list[Json]:
    out: list[Json] = []
    pending_results: list[Json] = []
    caps = opts.capabilities

    def flush_results(extra: list[Json] | None = None) -> None:
        if pending_results or extra:
            content: list[Json] = [*pending_results, *(extra or [])]
            out.append({"role": "user", "content": content})
            pending_results.clear()

    for message in req.messages:
        if message.role == "tool":
            for part in message.parts:
                if isinstance(part, ToolResultPart):
                    inner = [
                        _render_text(c) if isinstance(c, TextPart) else _render_image(c)
                        for c in part.content
                    ]
                    block: Json = {"type": "tool_result", "tool_use_id": part.tool_call_id}
                    if inner:
                        block["content"] = (
                            inner[0]["text"]
                            if len(inner) == 1
                            and inner[0]["type"] == "text"
                            and "cache_control" not in inner[0]
                            else inner
                        )
                    if part.is_error:
                        block["is_error"] = True
                    if part.cache_breakpoint:
                        block["cache_control"] = _cache_control(None)
                    pending_results.append(block)
            continue
        if message.role == "user":
            blocks = [
                _render_text(p) if isinstance(p, TextPart) else _render_image(p)
                for p in message.parts
                if isinstance(p, TextPart | ImagePart)
            ]
            if pending_results:
                flush_results(blocks)
            else:
                out.append({"role": "user", "content": _content(blocks)})
            continue
        flush_results()
        if message.role in ("system", "developer"):
            text_blocks = [_render_text(p) for p in message.parts if isinstance(p, TextPart)]
            if opts.upstream and not caps.mid_conversation_system:
                note = "[system note] " + "".join(b["text"] for b in text_blocks)
                out.append({"role": "user", "content": note})
                transforms.append("system_note")
            else:
                out.append({"role": "system", "content": _content(text_blocks)})
            continue
        blocks: list[Json] = []
        for part in message.parts:
            if isinstance(part, ReasoningPart):
                if opts.upstream and part.origin_provider != "anthropic":
                    transforms.append("dropped_reasoning")
                    continue
                blocks.append(_render_reasoning(part))
            elif isinstance(part, TextPart):
                blocks.append(_render_text(part))
        for call in message.tool_calls:
            blocks.append(
                {
                    "type": "tool_use",
                    "id": call.id,
                    "name": call.name,
                    "input": _tool_input(call, transforms),
                }
            )
        out.append({"role": "assistant", "content": _content(blocks)})
    flush_results()
    return out


# Keywords whose values are schemas, in a map by name, in a list, or one schema alone.
_SCHEMA_MAPS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")
_SCHEMA_LISTS = ("anyOf", "oneOf", "allOf", "prefixItems")
_SCHEMA_ONE = ("items", "additionalProperties", "not", "if", "then", "else", "contains")


def close_objects(schema: Any) -> tuple[Any, bool]:
    """The schema with every object closed to the properties it names, and whether any was open.

    Anthropic's structured output refuses an object schema unless it sets
    `additionalProperties` to false, while most clients leave it out. Closing
    an object never makes an answer invalid under the client's own schema,
    because an answer without extra properties fits both, so the translation
    closes every object it finds rather than refusing the request.
    """
    if not isinstance(schema, dict):
        return schema, False
    out: Json = dict(cast(Json, schema))
    changed = False
    for key in _SCHEMA_MAPS:
        named = out.get(key)
        if isinstance(named, dict):
            closed: Json = {}
            for name, sub in cast(Json, named).items():
                closed[name], was_open = close_objects(sub)
                changed |= was_open
            out[key] = closed
    for key in (*_SCHEMA_LISTS, "items"):
        listed = out.get(key)
        if isinstance(listed, list):
            parts: list[Any] = []
            for sub in cast(list[Any], listed):
                part, was_open = close_objects(sub)
                parts.append(part)
                changed |= was_open
            out[key] = parts
    for key in _SCHEMA_ONE:
        if isinstance(out.get(key), dict):
            out[key], was_open = close_objects(out[key])
            changed |= was_open
    kind = out.get("type")
    is_object = kind == "object" or (isinstance(kind, list) and "object" in kind)
    if (is_object or (kind is None and "properties" in out)) and out.get(
        "additionalProperties"
    ) is not False:
        out["additionalProperties"] = False
        changed = True
    return out, changed


def _render_tool(tool: ToolSpec) -> Json:
    out: Json = {"name": tool.name}
    if tool.description:
        out["description"] = tool.description
    out["input_schema"] = tool.parameters
    if tool.strict:
        out["strict"] = True
    if tool.cache_breakpoint:
        out["cache_control"] = _cache_control(None)
    return out


def _render_tool_choice(
    choice: ToolChoice, parallel: bool | None, opts: RenderOptions, transforms: list[str]
) -> Json:
    kinds = {"auto": "auto", "required": "any", "none": "none", "tool": "tool"}
    kind = kinds[choice.mode]
    if opts.upstream and kind in ("any", "tool") and opts.capabilities.forced_tool_choice is False:
        kind = "auto"
        transforms.append("tool_choice_relaxed")
    out: Json = {"type": kind}
    if kind == "tool":
        out["name"] = choice.name
    disable = (
        choice.disable_parallel
        if choice.disable_parallel is not None
        else (None if parallel is None else not parallel)
    )
    if disable is not None and kind != "none":
        out["disable_parallel_tool_use"] = disable
    return out


def _render_reasoning_config(
    reasoning: ReasoningConfig, opts: RenderOptions, body: Json, transforms: list[str]
) -> None:
    if not opts.upstream:
        if reasoning.kind != "effort":
            thinking: Json = {"type": reasoning.kind}
            if reasoning.budget_tokens is not None:
                thinking["budget_tokens"] = reasoning.budget_tokens
            if reasoning.display is not None:
                thinking["display"] = reasoning.display
            body["thinking"] = thinking
        if reasoning.effort is not None:
            body.setdefault("output_config", {})["effort"] = reasoning.effort
        return
    style = opts.capabilities.reasoning
    # An OpenAI client switches reasoning off with the effort 'none'.
    off = not reasoning.wants_reasoning or reasoning.effort == "none"
    if style in (None, "none") or off:
        if not off:
            transforms.append("reasoning_disabled")
        elif style == "effort" and opts.capabilities.reasoning_off is not None:
            body["thinking"] = {"type": opts.capabilities.reasoning_off}
        elif style == "effort":
            # Current models think by default, and most of them refuse every way to stop it.
            body.setdefault("output_config", {})["effort"] = "low"
            transforms.append("reasoning_kept_low")
        return
    if style == "effort":
        thinking = {"type": "adaptive"}
        if reasoning.display is not None:
            thinking["display"] = reasoning.display
        body["thinking"] = thinking
        effort = reasoning.effort
        if effort is None and reasoning.budget_tokens is not None:
            effort = effort_for_budget(reasoning.budget_tokens)
            transforms.append("reasoning_budget_to_effort")
        if effort == "minimal":
            effort = "low"
        if effort is not None:
            body.setdefault("output_config", {})["effort"] = effort
        return
    budget = reasoning.budget_tokens or BUDGET_FOR_EFFORT.get(reasoning.effort or "medium", 8192)
    limit = int(body.get("max_tokens", 0))
    if limit and budget >= limit:
        budget = max(1024, limit - 1)
        transforms.append("reasoning_budget_clamped")
    body["thinking"] = {"type": "enabled", "budget_tokens": budget}


def render_request(
    req: CanonicalRequest, *, model: str, options: RenderOptions | None = None
) -> tuple[Json, list[str]]:
    """Render a canonical request as an Anthropic Messages body, returning it with its transforms."""
    opts = options or RenderOptions()
    transforms: list[str] = []
    p = req.params
    max_tokens = opts.max_tokens if opts.max_tokens is not None else p.max_output_tokens
    body: Json = {"model": model, "max_tokens": max_tokens if max_tokens is not None else 4096}
    system_parts = [part for block in req.system for part in block.parts]
    if system_parts:
        body["system"] = _content([_render_text(t) for t in system_parts])
    body["messages"] = _render_messages(req, opts, transforms)
    tools = list(req.tools)
    fmt = p.response_format
    if fmt is not None and fmt.type != "text" and opts.upstream:
        structured = opts.capabilities.structured_output
        if fmt.type == "json_schema" and fmt.json_schema is not None and structured == "native":
            schema, was_open = close_objects(fmt.json_schema)
            if was_open:
                transforms.append("schema_closed")
            body.setdefault("output_config", {})["format"] = {
                "type": "json_schema",
                "schema": schema,
            }
        elif (
            fmt.type == "json_schema"
            and fmt.json_schema is not None
            and structured == "tool_emulation"
            and opts.capabilities.forced_tool_choice is not False
        ):
            tools.append(
                ToolSpec(
                    name=JSON_TOOL,
                    description="Return the final answer as JSON.",
                    parameters=fmt.json_schema,
                )
            )
            transforms.append("json_tool_emulation")
        else:
            note = "Respond with one valid JSON object and nothing else."
            if fmt.json_schema is not None:
                note += " It must match this JSON Schema: " + json.dumps(
                    fmt.json_schema, sort_keys=True, separators=(",", ":")
                )
            system = body.get("system")
            base = (
                [{"type": "text", "text": system}]
                if isinstance(system, str)
                else list(system or [])
            )
            body["system"] = [*base, {"type": "text", "text": note}]
            transforms.append("json_prompt_only")
    elif fmt is not None and fmt.type == "json_schema" and fmt.json_schema is not None:
        body.setdefault("output_config", {})["format"] = {
            "type": "json_schema",
            "schema": fmt.json_schema,
        }
    if tools:
        body["tools"] = [_render_tool(t) for t in tools]
    if "json_tool_emulation" in transforms:
        body["tool_choice"] = {"type": "tool", "name": JSON_TOOL}
    elif p.tool_choice is not None:
        body["tool_choice"] = _render_tool_choice(
            p.tool_choice, p.parallel_tool_calls, opts, transforms
        )
    elif p.parallel_tool_calls is False and req.tools:
        body["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
    if p.stop:
        body["stop_sequences"] = list(p.stop)
    sampling = {"temperature": p.temperature, "top_p": p.top_p, "top_k": p.top_k}
    if opts.upstream:
        if any(v is not None for v in sampling.values()):
            transforms.append("dropped_sampling_params")
        if p.seed is not None:
            # The Messages API has no seed, so the answer cannot be reproduced from one.
            transforms.append("dropped_seed")
    else:
        body.update({k: v for k, v in sampling.items() if v is not None})
    if p.reasoning is not None:
        _render_reasoning_config(p.reasoning, opts, body, transforms)
    if req.user is not None:
        body["metadata"] = {"user_id": req.user}
    top_cache = (
        opts.top_level_cache
        if opts.top_level_cache is not None
        else req.cache_hints.top_level_cache_control
    )
    if top_cache is not None:
        body["cache_control"] = top_cache
    if req.stream:
        body["stream"] = True
    if opts.include_controls:
        controls = req.controls.model_dump(exclude_defaults=True)
        if controls:
            body["switchyard"] = controls
    if opts.upstream:
        _trim_breakpoints(body, transforms)
    return body, transforms


def _trim_breakpoints(body: Json, transforms: list[str], limit: int = 4) -> None:
    """Keep at most four cache breakpoints, the API's limit, dropping the earliest ones first."""
    marked: list[Json] = []
    for tool in cast(list[Json], body.get("tools") or []):
        if "cache_control" in tool:
            marked.append(tool)
    system = body.get("system")
    if isinstance(system, list):
        marked.extend(b for b in cast(list[Json], system) if "cache_control" in b)
    for message in cast(list[Json], body["messages"]):
        content = message.get("content")
        if isinstance(content, list):
            marked.extend(b for b in cast(list[Json], content) if "cache_control" in b)
    allowed = limit - (1 if "cache_control" in body else 0)
    excess = len(marked) - max(allowed, 0)
    if excess > 0:
        for block in marked[:excess]:
            del block["cache_control"]
        transforms.append("cache_breakpoints_trimmed")


def normalize_body(body: Mapping[str, Any]) -> Json:
    """Bring an Anthropic body to the normal form `render_request` writes, for round-trip tests."""
    out = dict(body)
    if out.get("stream") is False:
        out.pop("stream")
    for key in ("tools", "stop_sequences", "switchyard"):
        if not out.get(key):
            out.pop(key, None)
    system = out.get("system")
    if isinstance(system, list) and len(cast(list[Json], system)) == 1:
        only = cast(list[Json], system)[0]
        if "cache_control" not in only:
            out["system"] = only["text"]
    if out.get("system") in ("", []):
        out.pop("system")
    messages: list[Json] = []
    for message in cast(list[Json], out.get("messages", [])):
        message = dict(message)
        content = message.get("content")
        if isinstance(content, list):
            blocks = [_normal_block(b) for b in cast(list[Json], content)]
            message["content"] = _content(blocks)
        messages.append(message)
    out["messages"] = messages
    for tool in cast(list[Json], out.get("tools") or []):
        if not tool.get("description"):
            tool.pop("description", None)
        if not tool.get("strict"):
            tool.pop("strict", None)
    choice = out.get("tool_choice")
    if isinstance(choice, dict) and cast(Json, choice).get("disable_parallel_tool_use") is False:
        out["tool_choice"] = {
            k: v for k, v in cast(Json, choice).items() if k != "disable_parallel_tool_use"
        }
    return out


def _normal_block(block: Json) -> Json:
    out = dict(block)
    if out.get("type") == "tool_result":
        if out.get("is_error") is False:
            out.pop("is_error")
        content = out.get("content")
        if isinstance(content, list) and len(cast(list[Json], content)) == 1:
            only = cast(list[Json], content)[0]
            if only.get("type") == "text" and "cache_control" not in only:
                out["content"] = only["text"]
        if out.get("content") in ("", []):
            out.pop("content")
    return out
