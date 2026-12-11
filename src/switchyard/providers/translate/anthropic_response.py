"""Anthropic Messages responses, whole and streamed, in and out of the canonical form.

Usage follows design section 6.4 as corrected for the current API, so
`input_tokens` in canonical usage counts every prompt token, cached and
written included, the cache-write split by TTL comes from `cache_creation`,
and reasoning tokens come from `output_tokens_details.thinking_tokens`. For
clients, `render_response` writes a whole message and `AnthropicStreamEncoder`
writes the event sequence the SDKs expect, which is `message_start`, content
blocks with their deltas, `message_delta` and `message_stop`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any, cast

from switchyard.core import jsonio
from switchyard.core.types import (
    CanonicalResponse,
    Finish,
    FinishReason,
    Message,
    Part,
    ReasoningDelta,
    ReasoningPart,
    StreamError,
    StreamEvent,
    StreamStart,
    TextDelta,
    TextPart,
    ToolCall,
    ToolCallDelta,
    Usage,
    UsageEvent,
)
from switchyard.providers.translate.anthropic_messages import JSON_TOOL, SY_SIGNATURE, signature_for

Json = dict[str, Any]

_STOP: dict[str, FinishReason] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
    "pause_turn": "stop",
}


def map_stop(reason: Any) -> FinishReason:
    return _STOP.get(str(reason), "stop") if reason is not None else "stop"


def stop_reason_for(resp_finish: FinishReason, stop_sequence: str | None) -> str:
    if resp_finish == "length":
        return "max_tokens"
    if resp_finish == "tool_calls":
        return "tool_use"
    if resp_finish == "content_filter":
        return "refusal"
    return "stop_sequence" if stop_sequence else "end_turn"


def normalize_usage(raw: Mapping[str, Any] | None) -> Usage | None:
    if not raw:
        return None
    uncached = int(raw.get("input_tokens") or 0)
    read = int(raw.get("cache_read_input_tokens") or 0)
    written = int(raw.get("cache_creation_input_tokens") or 0)
    split = cast(Json, raw.get("cache_creation") or {})
    one_hour = min(int(split.get("ephemeral_1h_input_tokens") or 0), written)
    output = int(raw.get("output_tokens") or 0)
    details = cast(Json, raw.get("output_tokens_details") or {})
    thinking = min(int(details.get("thinking_tokens") or 0), output)
    ttl = None
    if written:
        ttl = "1h" if one_hour == written else ("5m" if one_hour == 0 else "mixed")
    return Usage(
        input_tokens=uncached + read + written,
        cached_input_tokens=read,
        cache_write_tokens=written,
        cache_write_ttl=ttl,
        cache_write_1h_tokens=one_hour,
        output_tokens=output,
        reasoning_tokens=thinking,
    )


def usage_to_anthropic(usage: Usage) -> Json:
    out: Json = {
        "input_tokens": usage.input_tokens - usage.cached_input_tokens - usage.cache_write_tokens,
        "output_tokens": usage.output_tokens,
        "cache_creation_input_tokens": usage.cache_write_tokens,
        "cache_read_input_tokens": usage.cached_input_tokens,
    }
    if usage.cache_write_tokens:
        out["cache_creation"] = {
            "ephemeral_5m_input_tokens": usage.cache_write_tokens - usage.cache_write_1h_tokens,
            "ephemeral_1h_input_tokens": usage.cache_write_1h_tokens,
        }
    if usage.reasoning_tokens:
        out["output_tokens_details"] = {"thinking_tokens": usage.reasoning_tokens}
    return out


def parse_response(
    body: Mapping[str, Any], *, backend_id: str, catalog_model: str, json_tool: bool = False
) -> CanonicalResponse:
    parts: list[Part] = []
    calls: list[ToolCall] = []
    for block in cast(list[Json], body.get("content") or []):
        kind = block.get("type")
        if kind == "text":
            parts.append(TextPart(text=str(block.get("text", ""))))
        elif kind == "thinking":
            parts.append(
                ReasoningPart(
                    origin_provider="anthropic",
                    origin_model=catalog_model,
                    text=str(block.get("thinking", "")),
                    opaque={"signature": block.get("signature")},
                )
            )
        elif kind == "redacted_thinking":
            parts.append(
                ReasoningPart(
                    origin_provider="anthropic",
                    origin_model=catalog_model,
                    opaque={"redacted": block.get("data", "")},
                )
            )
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
    finish = map_stop(body.get("stop_reason"))
    if json_tool:
        emitted = [c for c in calls if c.name == JSON_TOOL]
        if emitted:
            parts.append(TextPart(text=emitted[0].arguments))
            calls = [c for c in calls if c.name != JSON_TOOL]
            finish = "stop"
    usage = normalize_usage(cast(Json | None, body.get("usage"))) or Usage(
        input_tokens=0, output_tokens=0, estimated=True
    )
    return CanonicalResponse(
        id=str(body.get("id", "")),
        model=catalog_model,
        backend_id=backend_id,
        message=Message(role="assistant", parts=parts, tool_calls=calls),
        finish_reason=finish,
        usage=usage,
        provider_request_id=str(body.get("id")) if body.get("id") else None,
        stop_sequence=body.get("stop_sequence")
        if isinstance(body.get("stop_sequence"), str)
        else None,
    )


def _reasoning_block(part: ReasoningPart) -> Json:
    opaque = part.opaque or {}
    if "redacted" in opaque:
        return {"type": "redacted_thinking", "data": opaque["redacted"]}
    return {"type": "thinking", "thinking": part.text or "", "signature": signature_for(part)}


def render_response(resp: CanonicalResponse, *, response_id: str) -> Json:
    content: list[Json] = []
    for part in resp.message.parts:
        if isinstance(part, ReasoningPart):
            content.append(_reasoning_block(part))
        elif isinstance(part, TextPart):
            content.append({"type": "text", "text": part.text})
    for call in resp.message.tool_calls:
        try:
            value: Any = json.loads(call.arguments) if call.arguments.strip() else {}
        except json.JSONDecodeError:
            value = {"_raw_arguments": call.arguments}
        content.append({"type": "tool_use", "id": call.id, "name": call.name, "input": value})
    return {
        "id": response_id,
        "type": "message",
        "role": "assistant",
        "model": resp.model,
        "content": content,
        "stop_reason": stop_reason_for(resp.finish_reason, resp.stop_sequence),
        "stop_sequence": resp.stop_sequence,
        "usage": usage_to_anthropic(resp.usage),
    }


class AnthropicEventParser:
    """Turns upstream Anthropic SSE events into canonical stream events."""

    def __init__(self, *, catalog_model: str, json_tool: bool = False) -> None:
        self.catalog_model = catalog_model
        self.json_tool = json_tool
        self.usage: Json = {}
        self.block_kinds: dict[int, str] = {}
        self.tool_index: dict[int, int] = {}
        self.json_blocks: set[int] = set()

    def parse(self, event: Mapping[str, Any]) -> list[StreamEvent]:
        kind = event.get("type")
        out: list[StreamEvent] = []
        if kind == "message_start":
            message = cast(Json, event.get("message") or {})
            self.usage.update(cast(Json, message.get("usage") or {}))
            out.append(
                StreamStart(
                    id=str(message.get("id", "")),
                    model=self.catalog_model,
                    provider_request_id=str(message.get("id") or "") or None,
                )
            )
        elif kind == "content_block_start":
            index = int(event.get("index", 0))
            block = cast(Json, event.get("content_block") or {})
            block_type = str(block.get("type"))
            self.block_kinds[index] = block_type
            if block_type == "tool_use":
                if self.json_tool and block.get("name") == JSON_TOOL:
                    self.json_blocks.add(index)
                else:
                    ordinal = len(self.tool_index)
                    self.tool_index[index] = ordinal
                    out.append(
                        ToolCallDelta(index=ordinal, id=block.get("id"), name=block.get("name"))
                    )
            elif block_type == "text" and block.get("text"):
                out.append(TextDelta(text=str(block["text"])))
            elif block_type == "redacted_thinking":
                out.append(ReasoningDelta(redacted=str(block.get("data", ""))))
        elif kind == "content_block_delta":
            index = int(event.get("index", 0))
            delta = cast(Json, event.get("delta") or {})
            delta_type = delta.get("type")
            if delta_type == "text_delta":
                out.append(TextDelta(text=str(delta.get("text", ""))))
            elif delta_type == "input_json_delta":
                partial = str(delta.get("partial_json", ""))
                if index in self.json_blocks:
                    out.append(TextDelta(text=partial))
                elif index in self.tool_index:
                    out.append(ToolCallDelta(index=self.tool_index[index], arguments=partial))
            elif delta_type == "thinking_delta":
                out.append(ReasoningDelta(text=str(delta.get("thinking", ""))))
            elif delta_type == "signature_delta":
                out.append(ReasoningDelta(signature=str(delta.get("signature", ""))))
        elif kind == "message_delta":
            delta = cast(Json, event.get("delta") or {})
            self.usage.update(
                {k: v for k, v in cast(Json, event.get("usage") or {}).items() if v is not None}
            )
            finish = map_stop(delta.get("stop_reason"))
            if self.json_blocks and finish == "tool_calls" and not self.tool_index:
                finish = "stop"
            stop_sequence = delta.get("stop_sequence")
            out.append(
                Finish(
                    finish_reason=finish,
                    stop_sequence=stop_sequence if isinstance(stop_sequence, str) else None,
                )
            )
            usage = normalize_usage(self.usage)
            if usage is not None:
                out.append(UsageEvent(usage=usage))
        return out


def _event(name: str, data: Json) -> bytes:
    return b"event: " + name.encode() + b"\ndata: " + jsonio.dumps(data) + b"\n\n"


class AnthropicStreamEncoder:
    """Writes canonical stream events as the Anthropic SSE sequence for a client.

    Input tokens are only known for sure at the end, so `message_start`
    carries an estimate and `message_delta` carries the real input, cache and
    output counts, which the SDKs fold into the final message.
    """

    def __init__(
        self,
        *,
        response_id: str,
        model: str,
        input_estimate: int,
        origin_provider: str = "anthropic",
    ) -> None:
        self.response_id = response_id
        self.model = model
        self.input_estimate = input_estimate
        self.origin_provider = origin_provider
        self.thinking_text = ""
        self.started = False
        self.open_index: int | None = None
        self.open_kind: str | None = None
        self.next_index = 0
        self.tool_blocks: dict[int, int] = {}
        self.finish: Finish | None = None
        self.usage: Usage | None = None
        self.thinking_signed = False

    def _start(self) -> list[bytes]:
        self.started = True
        message = {
            "id": self.response_id,
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {
                "input_tokens": self.input_estimate,
                "output_tokens": 1,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
            },
        }
        return [
            _event("message_start", {"type": "message_start", "message": message}),
            _event("ping", {"type": "ping"}),
        ]

    def _close(self) -> list[bytes]:
        if self.open_index is None:
            return []
        out: list[bytes] = []
        if self.open_kind == "thinking" and not self.thinking_signed:
            out.append(
                _event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": self.open_index,
                        "delta": {"type": "signature_delta", "signature": self._origin_signature()},
                    },
                )
            )
        out.append(
            _event("content_block_stop", {"type": "content_block_stop", "index": self.open_index})
        )
        self.open_index, self.open_kind = None, None
        return out

    def _open(self, kind: str, block: Json) -> list[bytes]:
        out = self._close()
        self.open_index, self.open_kind = self.next_index, kind
        self.next_index += 1
        self.thinking_signed = False
        self.thinking_text = ""
        out.append(
            _event(
                "content_block_start",
                {"type": "content_block_start", "index": self.open_index, "content_block": block},
            )
        )
        return out

    def encode(self, event: StreamEvent) -> list[bytes]:
        out: list[bytes] = [] if self.started else self._start()
        if isinstance(event, TextDelta):
            if self.open_kind != "text":
                out += self._open("text", {"type": "text", "text": ""})
            out.append(
                _event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": self.open_index,
                        "delta": {"type": "text_delta", "text": event.text},
                    },
                )
            )
        elif isinstance(event, ReasoningDelta):
            if event.redacted is not None:
                out += self._open(
                    "redacted_thinking", {"type": "redacted_thinking", "data": event.redacted}
                )
                out += self._close()
            else:
                if self.open_kind != "thinking":
                    out += self._open("thinking", {"type": "thinking", "thinking": ""})
                if event.text:
                    self.thinking_text += event.text
                    out.append(
                        _event(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": self.open_index,
                                "delta": {"type": "thinking_delta", "thinking": event.text},
                            },
                        )
                    )
                if event.signature:
                    self.thinking_signed = True
                    signature = (
                        event.signature
                        if self.origin_provider == "anthropic"
                        else self._origin_signature()
                    )
                    out.append(
                        _event(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": self.open_index,
                                "delta": {"type": "signature_delta", "signature": signature},
                            },
                        )
                    )
        elif isinstance(event, ToolCallDelta):
            if event.index not in self.tool_blocks:
                out += self._open(
                    "tool_use",
                    {
                        "type": "tool_use",
                        "id": event.id or f"toolu_{event.index}",
                        "name": event.name or "",
                        "input": {},
                    },
                )
                self.tool_blocks[event.index] = self.next_index - 1
            if event.arguments:
                out.append(
                    _event(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": self.tool_blocks[event.index],
                            "delta": {"type": "input_json_delta", "partial_json": event.arguments},
                        },
                    )
                )
        elif isinstance(event, Finish):
            out += self._close()
            self.finish = event
        elif isinstance(event, UsageEvent):
            self.usage = event.usage
        elif isinstance(event, StreamError):
            out += self._close()
            out.append(self.error("api_error", event.message))
        return out

    def _origin_signature(self) -> str:
        # The same form `signature_for` writes for whole responses, so a client
        # that sends this block back has it routed only where it is valid.
        digest = hashlib.sha256(self.thinking_text.encode()).hexdigest()[:16]
        return f"{SY_SIGNATURE}{self.origin_provider}:{self.model}:{digest}"

    def end(self) -> list[bytes]:
        out = ([] if self.started else self._start()) + self._close()
        finish = self.finish or Finish(finish_reason="stop")
        usage = usage_to_anthropic(self.usage) if self.usage else {"output_tokens": 0}
        delta = {
            "stop_reason": stop_reason_for(finish.finish_reason, finish.stop_sequence),
            "stop_sequence": finish.stop_sequence,
        }
        out.append(
            _event("message_delta", {"type": "message_delta", "delta": delta, "usage": usage})
        )
        out.append(_event("message_stop", {"type": "message_stop"}))
        return out

    @staticmethod
    def error(kind: str, message: str) -> bytes:
        return _event("error", {"type": "error", "error": {"type": kind, "message": message}})
