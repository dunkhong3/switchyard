"""OpenAI's Responses API, both requests and answers, out of and into the canonical form.

OpenAI's GPT-6 models refuse function tools over Chat Completions unless
`reasoning_effort` is none, while the Responses API takes tools at any effort,
so the gateway reaches OpenAI through this format (ADR 0028). A request
becomes a list of input items, in which a message keeps its role, an
assistant's tool call becomes a `function_call` item and a tool's answer a
`function_call_output` item. The answer comes back as a list of output items,
whole or as a stream of typed events, and its usage reports cached input and
reasoning tokens in its own field names. Every request sets `store` to false,
because the API otherwise keeps each response for at least 30 days, and we keep
no state at OpenAI.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any, cast

from switchyard.core.types import (
    CanonicalRequest,
    CanonicalResponse,
    Finish,
    FinishReason,
    ImagePart,
    Message,
    Part,
    ReasoningDelta,
    ReasoningPart,
    ResponseFormat,
    StreamEvent,
    StreamStart,
    TextDelta,
    TextPart,
    ToolCall,
    ToolCallDelta,
    ToolChoice,
    ToolResultPart,
    ToolSpec,
    Usage,
    UsageEvent,
)
from switchyard.providers.translate.anthropic_messages import close_objects
from switchyard.providers.translate.openai_response import estimate_tokens
from switchyard.providers.translate.reasoning import effort_for
from switchyard.providers.translate.schemas import require_every_property

Json = dict[str, Any]
# The API refuses an output limit below this many tokens.
MIN_OUTPUT_TOKENS = 16
# The longest `safety_identifier` the API accepts.
MAX_SAFETY_ID = 128


def _strict(schema: Any) -> tuple[Any, list[str]]:
    """A schema that strict mode accepts, which needs every object closed and every property
    required, and the names of what that took, neither of which makes an answer invalid
    under the client's own schema."""
    schema, was_open = close_objects(schema)
    schema, was_optional = require_every_property(schema)
    return schema, [
        n
        for n, done in (("schema_closed", was_open), ("schema_required_all", was_optional))
        if done
    ]


def _input_part(part: TextPart | ImagePart) -> Json:
    if isinstance(part, TextPart):
        return {"type": "input_text", "text": part.text}
    url = f"data:{part.media_type};base64,{part.data}" if part.source == "base64" else part.data
    return {"type": "input_image", "image_url": url, "detail": part.detail or "auto"}


def _input_content(parts: list[Any]) -> str | list[Json]:
    shown = [p for p in parts if isinstance(p, TextPart | ImagePart)]
    if len(shown) == 1 and isinstance(shown[0], TextPart):
        return shown[0].text
    if not shown:
        return ""
    return [_input_part(p) for p in shown]


def _tool_output(part: ToolResultPart) -> str | list[Json]:
    return _input_content(list(part.content))


def render_input(req: CanonicalRequest) -> tuple[list[Json], list[str]]:
    """The request's system blocks and messages as input items, with the transforms that took."""
    transforms: list[str] = []
    items: list[Json] = []
    for block in req.system:
        items.append({"role": block.role, "content": _input_content(list(block.parts))})
    for message in req.messages:
        if message.role == "tool":
            for part in message.parts:
                if isinstance(part, ToolResultPart):
                    items.append(
                        {
                            "type": "function_call_output",
                            "call_id": part.tool_call_id,
                            "output": _tool_output(part),
                        }
                    )
            continue
        # Earlier reasoning would go back only as an encrypted item, which we do not keep.
        reasoned = any(isinstance(p, ReasoningPart) for p in message.parts)
        if reasoned and "dropped_reasoning" not in transforms:
            transforms.append("dropped_reasoning")
        if message.name and "dropped_message_name" not in transforms:
            transforms.append("dropped_message_name")
        if message.role == "assistant":
            text = message.text()
            if text or not message.tool_calls:
                items.append({"role": "assistant", "content": text})
            for call in message.tool_calls:
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.name,
                        "arguments": call.arguments,
                    }
                )
            continue
        items.append({"role": message.role, "content": _input_content(list(message.parts))})
    return items, transforms


def render_tools(tools: list[ToolSpec]) -> tuple[list[Json], list[str]]:
    """Function tools in the flat shape this API takes.

    A tool that leaves `strict` out is made strict whenever its schema allows,
    which Chat Completions never did, so a tool the client did not make strict
    says `strict: false` to keep the meaning the client asked for.
    """
    transforms: list[str] = []
    rendered: list[Json] = []
    for tool in tools:
        parameters: Any = tool.parameters
        if tool.strict:
            parameters, done = _strict(parameters)
            transforms += [t for t in done if t not in transforms]
        out: Json = {"type": "function", "name": tool.name}
        if tool.description:
            out["description"] = tool.description
        out["parameters"] = parameters
        out["strict"] = tool.strict
        rendered.append(out)
    return rendered, transforms


def render_tool_choice(choice: ToolChoice) -> str | Json:
    if choice.mode == "tool":
        return {"type": "function", "name": choice.name}
    return choice.mode


def render_text_format(fmt: ResponseFormat) -> tuple[Json, list[str]]:
    """The `text.format` field, in which a JSON schema's name, schema and strictness sit directly."""
    if fmt.type != "json_schema":
        return {"type": fmt.type}, []
    spec: Json = {"type": "json_schema", "name": fmt.name or "response"}
    if fmt.description:
        spec["description"] = fmt.description
    transforms: list[str] = []
    if fmt.json_schema is not None:
        spec["schema"] = fmt.json_schema
        if fmt.strict:
            spec["schema"], transforms = _strict(fmt.json_schema)
    if fmt.strict is not None:
        spec["strict"] = fmt.strict
    return spec, transforms


def _safety_id(user: str) -> str:
    """The client's `user`, which the API takes as `safety_identifier`, hashed when too long."""
    return user if len(user) <= MAX_SAFETY_ID else hashlib.sha256(user.encode()).hexdigest()


def render_request(
    req: CanonicalRequest,
    *,
    model: str,
    max_output_tokens: int | None = None,
    stream: bool = False,
    sampling: bool = True,
    reasoning_off: bool = True,
    metadata: dict[str, str] | None = None,
    cache_key: str | None = None,
) -> tuple[Json, list[str]]:
    """Render a canonical request as a Responses API body, returning it with its transforms."""
    items, transforms = render_input(req)
    body: Json = {"model": model, "input": items, "store": False}
    p = req.params
    limit = max_output_tokens if max_output_tokens is not None else p.max_output_tokens
    if limit is not None:
        if limit < MIN_OUTPUT_TOKENS:
            limit = MIN_OUTPUT_TOKENS
            transforms.append("output_limit_raised")
        body["max_output_tokens"] = limit
    sampled = [
        (k, v) for k, v in (("temperature", p.temperature), ("top_p", p.top_p)) if v is not None
    ]
    if sampling:
        body.update(sampled)
    elif sampled:
        # Such a model takes only its default temperature and top_p (catalog notes).
        transforms.append("dropped_sampling_params")
    # The Responses API has no seed and no token log probabilities, and no stop
    # sequences either, which the adapter emulates by cutting the answer at one.
    for name, present in (
        ("dropped_seed", p.seed is not None),
        ("stop_emulated", bool(p.stop)),
        ("dropped_logprobs", p.logprobs_requested),
    ):
        if present:
            transforms.append(name)
    if req.tools:
        tools, done = render_tools(req.tools)
        body["tools"] = tools
        transforms += [t for t in done if t not in transforms]
    if p.tool_choice is not None:
        body["tool_choice"] = render_tool_choice(p.tool_choice)
    parallel = p.parallel_tool_calls
    if parallel is None and p.tool_choice is not None and p.tool_choice.disable_parallel:
        parallel = False
    if parallel is not None:
        body["parallel_tool_calls"] = parallel
    if p.response_format is not None and p.response_format.type != "text":
        fmt, done = render_text_format(p.response_format)
        body["text"] = {"format": fmt}
        transforms += [t for t in done if t not in transforms]
    if p.reasoning is not None:
        # A budget or adaptive thinking from an Anthropic client becomes the nearest effort
        # level, and switching thinking off is the effort 'none', because leaving the effort
        # out means 'medium'. Some models refuse 'none', and none of their pages lists 'minimal'.
        effort = effort_for(p.reasoning) or "none"
        if effort == "none" and not reasoning_off:
            effort = "low"
            transforms.append("reasoning_kept_low")
        body["reasoning"] = {"effort": "low" if effort == "minimal" else effort}
    if stream:
        body["stream"] = True
    if req.user is not None:
        body["safety_identifier"] = _safety_id(req.user)
    if metadata:
        body["metadata"] = metadata
    key = cache_key if cache_key is not None else req.cache_hints.key
    if key is not None:
        body["prompt_cache_key"] = key
    return body, transforms


# Parsing answers into the canonical form.


def normalize_usage(raw: Mapping[str, Any] | None) -> Usage | None:
    """Map this API's usage onto canonical usage, or return None when there is none."""
    if not raw:
        return None
    given = int(raw.get("input_tokens") or 0)
    produced = int(raw.get("output_tokens") or 0)
    idetails = cast(Json, raw.get("input_tokens_details") or {})
    odetails = cast(Json, raw.get("output_tokens_details") or {})
    cached = min(int(idetails.get("cached_tokens") or 0), given)
    written = int(idetails.get("cache_write_tokens") or idetails.get("cache_creation_tokens") or 0)
    return Usage(
        input_tokens=given,
        cached_input_tokens=cached,
        cache_write_tokens=min(written, given - cached),
        output_tokens=produced,
        reasoning_tokens=min(int(odetails.get("reasoning_tokens") or 0), produced),
    )


def finish_of(body: Mapping[str, Any], *, calls: bool, refused: bool) -> FinishReason:
    """Why an answer ended, which a refusal or an incomplete status says before any tool call."""
    if refused:
        return "content_filter"
    if body.get("status") == "incomplete":
        details = cast(Json, body.get("incomplete_details") or {})
        return "content_filter" if details.get("reason") == "content_filter" else "length"
    return "tool_calls" if calls else "stop"


def _summary(item: Mapping[str, Any]) -> str:
    return "".join(
        str(s.get("text") or "")
        for s in cast(list[Any], item.get("summary") or [])
        if isinstance(s, dict)
    )


def first_stop(text: str, stops: Sequence[str]) -> tuple[int, str] | None:
    """Where the earliest stop sequence in a text begins, and which one it is."""
    found = [(i, s) for s in stops if s and (i := text.find(s)) >= 0]
    return min(found, key=lambda f: (f[0], -len(f[1]))) if found else None


def parse_response(
    body: Mapping[str, Any],
    *,
    backend_id: str,
    catalog_model: str,
    stops: Sequence[str] = (),
) -> CanonicalResponse:
    """The answer, cut where the first stop sequence appears, with everything after it
    dropped, tool calls included, as it would be had the model stopped there."""
    texts: list[str] = []
    reasoning: list[str] = []
    calls: list[ToolCall] = []
    refused = False
    stopped: str | None = None
    for raw in cast(list[Any], body.get("output") or []):
        if stopped is not None:
            break
        if not isinstance(raw, dict):
            continue
        item = cast(Json, raw)
        kind = item.get("type")
        if kind == "message":
            for content in cast(list[Any], item.get("content") or []):
                if not isinstance(content, dict):
                    continue
                part = cast(Json, content)
                if part.get("type") == "output_text":
                    texts.append(str(part.get("text") or ""))
                    joined = "".join(texts)
                    if stops and (found := first_stop(joined, stops)) is not None:
                        texts, stopped = [joined[: found[0]]], found[1]
                        break
                elif part.get("type") == "refusal":
                    refused = True
                    texts.append(str(part.get("refusal") or ""))
        elif kind == "function_call":
            calls.append(
                ToolCall(
                    id=str(item.get("call_id") or item.get("id") or ""),
                    name=str(item.get("name") or ""),
                    arguments=str(item.get("arguments") or ""),
                )
            )
        elif kind == "reasoning" and (summary := _summary(item)):
            reasoning.append(summary)
    parts: list[Part] = []
    if reasoning:
        parts.append(
            ReasoningPart(
                origin_provider="openai", origin_model=catalog_model, text="\n\n".join(reasoning)
            )
        )
    text = "".join(texts)
    if text:
        parts.append(TextPart(text=text))
    usage = normalize_usage(cast(Json | None, body.get("usage")))
    if usage is None:
        usage = Usage(input_tokens=0, output_tokens=estimate_tokens(text), estimated=True)
    response_id = str(body.get("id") or "")
    return CanonicalResponse(
        id=response_id,
        model=catalog_model,
        backend_id=backend_id,
        message=Message(role="assistant", parts=parts, tool_calls=calls),
        finish_reason="stop"
        if stopped is not None
        else finish_of(body, calls=bool(calls), refused=refused),
        usage=usage,
        provider_request_id=response_id or None,
        created=int(body["created_at"]) if isinstance(body.get("created_at"), int) else None,
        stop_sequence=stopped,
    )


class ResponsesEventParser:
    """Turns the API's typed stream events into canonical stream events.

    A function call's arguments arrive as deltas that name their output item,
    so each call gets the next tool index when its item is added, and a final
    event that carries more of the arguments than the deltas did supplies the
    rest. The final `response.completed` or `response.incomplete` event carries
    the status and the usage, and `done` records that one arrived. With stop
    sequences, text is held back by the length of the longest one less a
    character, so a sequence split across deltas is still found, and once one
    appears nothing more is shown, while the events up to the final one are
    still read for its exact usage.
    """

    def __init__(self, *, catalog_model: str, stops: Sequence[str] = ()) -> None:
        self.catalog_model = catalog_model
        self.started = False
        self.done = False
        self.refused = False
        self._by_item: dict[str, int] = {}
        self._by_output: dict[int, int] = {}
        self._arguments: dict[int, str] = {}
        self.stops = tuple(s for s in stops if s)
        self._keep = max((len(s) for s in self.stops), default=1) - 1
        self._held = ""
        self.stop_sequence: str | None = None

    def _text(self, delta: str) -> list[StreamEvent]:
        if not self.stops:
            return [TextDelta(text=delta)] if delta else []
        pending = self._held + delta
        found = first_stop(pending, self.stops)
        if found is not None:
            self.stop_sequence, self._held = found[1], ""
            shown = pending[: found[0]]
        else:
            cut = max(0, len(pending) - self._keep)
            shown, self._held = pending[:cut], pending[cut:]
        return [TextDelta(text=shown)] if shown else []

    def _flush(self) -> list[StreamEvent]:
        held, self._held = self._held, ""
        return [TextDelta(text=held)] if held else []

    def _index(self, event: Mapping[str, Any]) -> int | None:
        item_id = event.get("item_id")
        if isinstance(item_id, str) and item_id in self._by_item:
            return self._by_item[item_id]
        output = event.get("output_index")
        return self._by_output.get(output) if isinstance(output, int) else None

    def _rest(self, index: int | None, full: Any) -> list[StreamEvent]:
        """The part of a call's final arguments that its deltas did not carry."""
        if index is None or not isinstance(full, str):
            return []
        sent = self._arguments.get(index, "")
        if len(full) <= len(sent) or not full.startswith(sent):
            return []
        self._arguments[index] = full
        return [ToolCallDelta(index=index, arguments=full[len(sent) :])]

    def parse(self, event: Mapping[str, Any]) -> list[StreamEvent]:
        kind = event.get("type")
        out: list[StreamEvent] = []
        final = kind in ("response.completed", "response.incomplete")
        if self.stop_sequence is not None and not final:
            # The answer ended at the stop sequence, so what follows is only read, not shown.
            return out
        if not self.started and kind in ("response.created", "response.in_progress"):
            self.started = True
            response = cast(Json, event.get("response") or {})
            response_id = str(response.get("id") or "")
            out.append(
                StreamStart(
                    id=response_id,
                    model=self.catalog_model,
                    provider_request_id=response_id or None,
                )
            )
        elif kind == "response.output_item.added":
            item = cast(Json, event.get("item") or {})
            if item.get("type") == "function_call":
                index = len(self._arguments)
                if isinstance(item.get("id"), str):
                    self._by_item[item["id"]] = index
                if isinstance(event.get("output_index"), int):
                    self._by_output[event["output_index"]] = index
                self._arguments[index] = str(item.get("arguments") or "")
                out.append(
                    ToolCallDelta(
                        index=index,
                        id=item.get("call_id"),
                        name=item.get("name"),
                        arguments=self._arguments[index],
                    )
                )
        elif kind == "response.function_call_arguments.delta":
            index, delta = self._index(event), str(event.get("delta") or "")
            if index is not None and delta:
                self._arguments[index] += delta
                out.append(ToolCallDelta(index=index, arguments=delta))
        elif kind == "response.function_call_arguments.done":
            out += self._rest(self._index(event), event.get("arguments"))
        elif kind == "response.output_item.done":
            item = cast(Json, event.get("item") or {})
            if item.get("type") == "function_call":
                out += self._rest(self._index(event), item.get("arguments"))
        elif kind == "response.output_text.delta":
            out += self._text(str(event.get("delta") or ""))
        elif kind == "response.output_text.done":
            out += self._flush()
        elif kind == "response.refusal.delta":
            self.refused = True
            if delta := str(event.get("delta") or ""):
                out.append(TextDelta(text=delta))
        elif kind == "response.reasoning_summary_text.delta":
            if delta := str(event.get("delta") or ""):
                out.append(ReasoningDelta(text=delta))
        elif final:
            self.done = True
            out += self._flush()
            response = cast(Json, event.get("response") or {})
            finish = (
                "stop"
                if self.stop_sequence is not None
                else finish_of(response, calls=bool(self._arguments), refused=self.refused)
            )
            out.append(Finish(finish_reason=finish, stop_sequence=self.stop_sequence))
            usage = normalize_usage(cast(Json | None, response.get("usage")))
            if usage is not None:
                out.append(UsageEvent(usage=usage))
        return out
