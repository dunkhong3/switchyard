"""Translation between OpenAI Chat Completions requests and the canonical request.

`parse_request` reads a client's body into a `CanonicalRequest`, returning
400 for anything we cannot serve rather than dropping it silently (design
section 5.1). `render_request` writes a canonical request back out, either for
an OpenAI-compatible upstream or, with the client's own model name and
controls, as the inbound body again, which is what the round-trip property
tests compare after `normalize_body`.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any, cast

from pydantic import ValidationError

from switchyard.core.errors import InvalidRequestError
from switchyard.core.types import (
    CacheHints,
    CanonicalRequest,
    GenerationParams,
    ImagePart,
    Message,
    Part,
    ReasoningConfig,
    ReasoningPart,
    ResponseFormat,
    RoutingControls,
    SystemBlock,
    TextPart,
    ToolCall,
    ToolChoice,
    ToolResultPart,
    ToolSpec,
)
from switchyard.providers.translate.reasoning import effort_for

ACCEPTED_PARAMS = frozenset(
    {
        "model",
        "messages",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "response_format",
        "stream",
        "stream_options",
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "stop",
        "seed",
        "logprobs",
        "top_logprobs",
        "reasoning_effort",
        "user",
        "metadata",
        "prompt_cache_key",
        "n",
        "switchyard",
    }
)
_NULLABLE_MESSAGE_KEYS = frozenset({"refusal", "audio", "function_call", "annotations"})
_MESSAGE_KEYS = frozenset({"role", "content", "name", "tool_calls", "tool_call_id"})

Json = dict[str, Any]


def _bad(message: str, param: str) -> InvalidRequestError:
    return InvalidRequestError(message, param=param)


def _as_dict(value: Any, param: str) -> Json:
    if not isinstance(value, dict):
        raise _bad(f"{param} must be an object", param)
    return cast(Json, value)


def _as_list(value: Any, param: str) -> list[Any]:
    if not isinstance(value, list):
        raise _bad(f"{param} must be an array", param)
    return cast(list[Any], value)


def _cache_flags(part: Json) -> dict[str, Any]:
    control = part.get("cache_control")
    if not isinstance(control, dict):
        return {}
    ttl = cast(Json, control).get("ttl")
    return {"cache_breakpoint": True, "cache_ttl": ttl if isinstance(ttl, str) else None}


def _text_parts(content: Any, param: str) -> list[TextPart]:
    if isinstance(content, str):
        return [TextPart(text=content)]
    parts: list[TextPart] = []
    for i, raw in enumerate(_as_list(content, param)):
        part = _as_dict(raw, f"{param}[{i}]")
        if part.get("type") != "text" or not isinstance(part.get("text"), str):
            raise _bad("only text parts are allowed here", f"{param}[{i}]")
        parts.append(TextPart(text=part["text"], **_cache_flags(part)))
    return parts


def _image_part(part: Json, param: str) -> ImagePart:
    image = _as_dict(part.get("image_url"), f"{param}.image_url")
    url = image.get("url")
    if not isinstance(url, str):
        raise _bad("image_url.url must be a string", f"{param}.image_url.url")
    detail = image.get("detail")
    detail_text = detail if isinstance(detail, str) else None
    if url.startswith("data:") and ";base64," in url:
        head, _, data = url.partition(";base64,")
        return ImagePart(source="base64", media_type=head[5:], data=data, detail=detail_text)
    return ImagePart(source="url", data=url, detail=detail_text)


def _content_parts(content: Any, param: str) -> list[Part]:
    if content is None:
        return []
    if isinstance(content, str):
        return [TextPart(text=content)] if content != "" else []
    parts: list[Part] = []
    for i, raw in enumerate(_as_list(content, param)):
        part = _as_dict(raw, f"{param}[{i}]")
        kind = part.get("type")
        if kind == "text" and isinstance(part.get("text"), str):
            parts.append(TextPart(text=part["text"], **_cache_flags(part)))
        elif kind == "image_url":
            parts.append(_image_part(part, f"{param}[{i}]"))
        else:
            raise _bad(f"content part type {kind!r} is not supported", f"{param}[{i}].type")
    return parts


def _tool_calls(raw: Any, param: str) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for i, item in enumerate(_as_list(raw, param)):
        call = _as_dict(item, f"{param}[{i}]")
        fn = _as_dict(call.get("function"), f"{param}[{i}].function")
        if call.get("type", "function") != "function":
            raise _bad("only function tool calls are supported", f"{param}[{i}].type")
        args = fn.get("arguments", "")
        if not isinstance(args, str):
            raise _bad(
                "function.arguments must be a JSON string", f"{param}[{i}].function.arguments"
            )
        calls.append(
            ToolCall(id=str(call.get("id", "")), name=str(fn.get("name", "")), arguments=args)
        )
    return calls


def parse_messages(raw: Any, strict: bool = True) -> tuple[list[SystemBlock], list[Message]]:
    system: list[SystemBlock] = []
    messages: list[Message] = []
    leading = True
    for i, item in enumerate(_as_list(raw, "messages")):
        param = f"messages[{i}]"
        m = _as_dict(item, param)
        extra = set(m) - _MESSAGE_KEYS
        if strict:
            for key in extra:
                if key not in _NULLABLE_MESSAGE_KEYS or m[key] not in (None, [], ""):
                    raise _bad(f"message field {key!r} is not supported", f"{param}.{key}")
        role = m.get("role")
        name = m.get("name") if isinstance(m.get("name"), str) else None
        if role in ("system", "developer"):
            parts = _text_parts(m.get("content", ""), f"{param}.content")
            if leading:
                system.append(SystemBlock(role=role, parts=parts))
            else:
                messages.append(Message(role=role, parts=list[Part](parts), name=name))
            continue
        leading = False
        if role == "user":
            messages.append(
                Message(
                    role="user",
                    parts=_content_parts(m.get("content"), f"{param}.content"),
                    name=name,
                )
            )
        elif role == "assistant":
            parts = _content_parts(m.get("content"), f"{param}.content")
            calls = (
                _tool_calls(m["tool_calls"], f"{param}.tool_calls") if m.get("tool_calls") else []
            )
            messages.append(Message(role="assistant", parts=parts, tool_calls=calls, name=name))
        elif role == "tool":
            call_id = m.get("tool_call_id")
            if not isinstance(call_id, str):
                raise _bad("tool messages need a tool_call_id", f"{param}.tool_call_id")
            content = m.get("content", "")
            texts = _text_parts(content, f"{param}.content") if content != "" else []
            result = ToolResultPart(tool_call_id=call_id, content=list[TextPart | ImagePart](texts))
            messages.append(Message(role="tool", parts=[result]))
        else:
            raise _bad(f"unknown role {role!r}", f"{param}.role")
    return system, messages


def _tools(raw: Any) -> list[ToolSpec]:
    specs: list[ToolSpec] = []
    for i, item in enumerate(_as_list(raw, "tools")):
        tool = _as_dict(item, f"tools[{i}]")
        if tool.get("type", "function") != "function":
            raise _bad("only function tools are supported", f"tools[{i}].type")
        fn = _as_dict(tool.get("function"), f"tools[{i}].function")
        params = fn.get("parameters", {"type": "object", "properties": {}})
        specs.append(
            ToolSpec(
                name=str(fn.get("name", "")),
                description=str(fn.get("description") or ""),
                parameters=_as_dict(params, f"tools[{i}].function.parameters"),
                strict=bool(fn.get("strict", False)),
            )
        )
    return specs


def _tool_choice(raw: Any) -> ToolChoice:
    if raw in ("auto", "none", "required"):
        return ToolChoice(mode=raw)
    choice = _as_dict(raw, "tool_choice")
    fn = _as_dict(choice.get("function"), "tool_choice.function")
    return ToolChoice(mode="tool", name=str(fn.get("name", "")))


def _response_format(raw: Any) -> ResponseFormat:
    fmt = _as_dict(raw, "response_format")
    kind = fmt.get("type")
    if kind in ("text", "json_object"):
        return ResponseFormat(type=kind)
    if kind == "json_schema":
        spec = _as_dict(fmt.get("json_schema"), "response_format.json_schema")
        schema = spec.get("schema")
        return ResponseFormat(
            type="json_schema",
            name=spec.get("name"),
            schema=_as_dict(schema, "response_format.json_schema.schema")
            if schema is not None
            else None,
            strict=spec.get("strict"),
            description=spec.get("description"),
        )
    raise _bad(f"response_format type {kind!r} is not supported", "response_format.type")


def parse_controls(raw: Any) -> RoutingControls:
    if raw is None:
        return RoutingControls()
    data = _as_dict(raw, "switchyard")
    try:
        return RoutingControls.model_validate(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(p) for p in first["loc"])
        raise _bad(f"switchyard.{loc}: {first['msg']}", f"switchyard.{loc}") from exc


def parse_request(
    body: Mapping[str, Any],
    *,
    request_id: str,
    received_at: datetime,
    app: str = "default",
    key_id: str = "",
    strict: bool = True,
) -> CanonicalRequest:
    """Parse an OpenAI Chat Completions body; `strict` rejects parameters we cannot serve."""
    if strict:
        for key in body:
            if key not in ACCEPTED_PARAMS:
                raise _bad(f"parameter {key!r} is not supported", key)
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise _bad("model is required", "model")
    if "messages" not in body:
        raise _bad("messages is required", "messages")
    system, messages = parse_messages(body["messages"], strict=strict)
    stop_raw = body.get("stop")
    stop = (
        [stop_raw]
        if isinstance(stop_raw, str)
        else [str(s) for s in _as_list(stop_raw, "stop")]
        if stop_raw
        else []
    )
    max_field = (
        "max_completion_tokens"
        if body.get("max_completion_tokens") is not None
        else ("max_tokens" if body.get("max_tokens") is not None else None)
    )
    stream_options = _as_dict(body.get("stream_options") or {}, "stream_options")
    if strict:
        for key in stream_options:
            if key not in ("include_usage", "include_obfuscation"):
                raise _bad(f"stream_options.{key} is not supported", f"stream_options.{key}")
    metadata_raw = _as_dict(body.get("metadata") or {}, "metadata")
    if not all(isinstance(v, str) for v in metadata_raw.values()):
        raise _bad("metadata values must be strings", "metadata")
    effort = body.get("reasoning_effort")
    try:
        params = GenerationParams(
            max_output_tokens=body.get(max_field) if max_field else None,
            max_tokens_field=max_field,
            temperature=body.get("temperature"),
            top_p=body.get("top_p"),
            stop=stop,
            stop_was_string=isinstance(stop_raw, str),
            seed=body.get("seed"),
            tool_choice=_tool_choice(body["tool_choice"])
            if body.get("tool_choice") is not None
            else None,
            parallel_tool_calls=body.get("parallel_tool_calls"),
            response_format=_response_format(body["response_format"])
            if body.get("response_format")
            else None,
            reasoning=ReasoningConfig(effort=effort, kind="effort")
            if isinstance(effort, str)
            else None,
            logprobs=body.get("top_logprobs") if body.get("logprobs") else None,
            logprobs_requested=bool(body.get("logprobs")),
            n=int(body.get("n") or 1),
        )
        return CanonicalRequest(
            request_id=request_id,
            received_at=received_at,
            app=app,
            key_id=key_id,
            inbound="openai_chat",
            requested_model=model,
            system=system,
            messages=messages,
            tools=_tools(body["tools"]) if body.get("tools") else [],
            params=params,
            stream=bool(body.get("stream", False)),
            stream_include_usage=bool(stream_options.get("include_usage", False)),
            controls=parse_controls(body.get("switchyard")),
            cache_hints=CacheHints(key=body.get("prompt_cache_key")),
            metadata=cast(dict[str, str], metadata_raw),
            user=body.get("user"),
        )
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(p) for p in first["loc"])
        raise _bad(f"{loc}: {first['msg']}", loc or "messages") from exc
    except ValueError as exc:
        raise _bad(str(exc), "messages") from exc


# Rendering out of the canonical form.


def _render_text(part: TextPart) -> Json:
    out: Json = {"type": "text", "text": part.text}
    if part.cache_breakpoint:
        out["cache_control"] = {
            "type": "ephemeral",
            **({"ttl": part.cache_ttl} if part.cache_ttl else {}),
        }
    return out


def _render_image(part: ImagePart) -> Json:
    url = f"data:{part.media_type};base64,{part.data}" if part.source == "base64" else part.data
    image: Json = {"url": url}
    if part.detail:
        image["detail"] = part.detail
    return {"type": "image_url", "image_url": image}


def _render_content(parts: list[Part]) -> str | list[Json] | None:
    shown = [p for p in parts if isinstance(p, TextPart | ImagePart)]
    if not shown:
        return None
    if len(shown) == 1 and isinstance(shown[0], TextPart) and not shown[0].cache_breakpoint:
        return shown[0].text
    return [_render_text(p) if isinstance(p, TextPart) else _render_image(p) for p in shown]


def render_messages(req: CanonicalRequest) -> tuple[list[Json], list[str]]:
    """Render system blocks and messages, returning them with any transforms applied."""
    transforms: list[str] = []
    out: list[Json] = []
    for block in req.system:
        out.append({"role": block.role, "content": _render_content(list[Part](block.parts)) or ""})
    for message in req.messages:
        if message.role == "tool":
            for part in message.parts:
                if isinstance(part, ToolResultPart):
                    texts = list[Part]([p for p in part.content if isinstance(p, TextPart)])
                    out.append(
                        {
                            "role": "tool",
                            "tool_call_id": part.tool_call_id,
                            "content": _render_content(texts) or "",
                        }
                    )
            continue
        if any(isinstance(p, ReasoningPart) for p in message.parts):
            transforms.append("dropped_reasoning")
        item: Json = {"role": message.role}
        content = _render_content(message.parts)
        if message.role == "assistant":
            item["content"] = (
                content if content is not None else (None if message.tool_calls else "")
            )
        else:
            item["content"] = content if content is not None else ""
        if message.name:
            item["name"] = message.name
        if message.tool_calls:
            item["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                }
                for c in message.tool_calls
            ]
        out.append(item)
    return out, transforms


def render_tools(tools: list[ToolSpec]) -> list[Json]:
    rendered: list[Json] = []
    for tool in tools:
        fn: Json = {"name": tool.name}
        if tool.description:
            fn["description"] = tool.description
        fn["parameters"] = tool.parameters
        if tool.strict:
            fn["strict"] = True
        rendered.append({"type": "function", "function": fn})
    return rendered


def render_tool_choice(choice: ToolChoice) -> str | Json:
    if choice.mode == "tool":
        return {"type": "function", "function": {"name": choice.name}}
    return choice.mode


def render_response_format(fmt: ResponseFormat) -> Json:
    if fmt.type != "json_schema":
        return {"type": fmt.type}
    spec: Json = {"name": fmt.name or "response"}
    if fmt.description:
        spec["description"] = fmt.description
    if fmt.json_schema is not None:
        spec["schema"] = fmt.json_schema
    if fmt.strict is not None:
        spec["strict"] = fmt.strict
    return {"type": "json_schema", "json_schema": spec}


def render_request(
    req: CanonicalRequest,
    *,
    model: str,
    max_output_tokens: int | None = None,
    max_tokens_param: str | None = None,
    stream: bool | None = None,
    include_usage: bool | None = None,
    include_controls: bool = False,
    metadata: dict[str, str] | None = None,
    cache_key: str | None = None,
) -> tuple[Json, list[str]]:
    """Render a canonical request as an OpenAI Chat body, returning it with its transforms."""
    messages, transforms = render_messages(req)
    body: Json = {"model": model, "messages": messages}
    p = req.params
    limit = max_output_tokens if max_output_tokens is not None else p.max_output_tokens
    if limit is not None:
        body[max_tokens_param or p.max_tokens_field or "max_tokens"] = limit
    for key, value in (("temperature", p.temperature), ("top_p", p.top_p), ("seed", p.seed)):
        if value is not None:
            body[key] = value
    if p.stop:
        body["stop"] = p.stop[0] if p.stop_was_string and len(p.stop) == 1 else list(p.stop)
    if req.tools:
        body["tools"] = render_tools(req.tools)
    if p.tool_choice is not None:
        body["tool_choice"] = render_tool_choice(p.tool_choice)
    if p.parallel_tool_calls is not None:
        body["parallel_tool_calls"] = p.parallel_tool_calls
    if p.response_format is not None:
        body["response_format"] = render_response_format(p.response_format)
    if p.reasoning is not None:
        # A budget or adaptive thinking from an Anthropic client becomes the
        # nearest effort level, and a request to switch thinking off sends none.
        effort = effort_for(p.reasoning)
        if effort is not None:
            body["reasoning_effort"] = effort
    if p.logprobs_requested:
        body["logprobs"] = True
        if p.logprobs is not None:
            body["top_logprobs"] = p.logprobs
    if p.n != 1:
        body["n"] = p.n
    is_stream = req.stream if stream is None else stream
    if is_stream:
        body["stream"] = True
        if include_usage if include_usage is not None else req.stream_include_usage:
            body["stream_options"] = {"include_usage": True}
    if req.user is not None:
        body["user"] = req.user
    if metadata:
        body["metadata"] = metadata
    key = cache_key if cache_key is not None else req.cache_hints.key
    if key is not None:
        body["prompt_cache_key"] = key
    if include_controls:
        controls = req.controls.model_dump(exclude_defaults=True)
        if controls:
            body["switchyard"] = controls
    return body, transforms


def normalize_body(body: Mapping[str, Any]) -> Json:
    """Bring an OpenAI body to the normal form `render_request` writes, for round-trip tests.

    The normal form leaves out defaults that carry no meaning, such as an empty
    tool description or `strict: false`, writes a lone text part as a plain
    string and an empty assistant reply next to tool calls as null, all of
    which every OpenAI-compatible server reads the same way.
    """
    out = dict(body)
    if out.get("stream") is False:
        out.pop("stream")
    if out.get("n") == 1:
        out.pop("n")
    if not out.get("logprobs"):
        out.pop("logprobs", None)
        out.pop("top_logprobs", None)
    options = cast(Json, out.get("stream_options") or {})
    if not options.get("include_usage") or not out.get("stream"):
        out.pop("stream_options", None)
    else:
        out["stream_options"] = {"include_usage": True}
    for key in ("tools", "metadata", "switchyard"):
        if not out.get(key):
            out.pop(key, None)
    fmt = out.get("response_format")
    if isinstance(fmt, dict) and cast(Json, fmt).get("type") == "json_schema":
        spec = dict(cast(Json, cast(Json, fmt).get("json_schema") or {}))
        spec.setdefault("name", "response")
        out["response_format"] = {"type": "json_schema", "json_schema": spec}
    tools = [dict(t) for t in cast(list[Json], out.get("tools") or [])]
    for tool in tools:
        fn = dict(cast(Json, tool["function"]))
        if not fn.get("description"):
            fn.pop("description", None)
        if not fn.get("strict"):
            fn.pop("strict", None)
        tool["function"] = fn
    if tools:
        out["tools"] = tools
    out["messages"] = [_normal_message(m) for m in cast(list[Json], out.get("messages") or [])]
    return out


def _normal_message(message: Json) -> Json:
    out = dict(message)
    for key in _NULLABLE_MESSAGE_KEYS:
        if out.get(key) in (None, [], ""):
            out.pop(key, None)
    content = out.get("content")
    if isinstance(content, list):
        parts = cast(list[Json], content)
        if len(parts) == 1 and parts[0].get("type") == "text" and "cache_control" not in parts[0]:
            out["content"] = parts[0]["text"]
        elif not parts:
            out["content"] = ""
    if out.get("role") == "assistant" and out.get("tool_calls"):
        if out.get("content") in ("", None):
            out["content"] = None
        out["tool_calls"] = [{**c, "type": "function"} for c in cast(list[Json], out["tool_calls"])]
    elif out.get("role") == "assistant" and out.get("content") is None:
        out["content"] = ""
    return out
