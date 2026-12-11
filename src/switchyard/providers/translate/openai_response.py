"""OpenAI Chat responses, both whole and streamed, in and out of the canonical form.

Upstream responses are parsed into a `CanonicalResponse` or a run of stream
events, with usage normalized as design section 6.4 describes. For clients,
`render_response` writes a whole response and `OpenAIStreamEncoder` writes
the SSE chunks, ending with `data: [DONE]`. OpenAI-format clients never get
reasoning text, because the format has no place for it (design section 6.7).
"""

from __future__ import annotations

import math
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
    TokenLogprob,
    ToolCall,
    ToolCallDelta,
    TopLogprob,
    Usage,
    UsageEvent,
)

Json = dict[str, Any]

_FINISH: dict[str, FinishReason] = {
    "stop": "stop",
    "length": "length",
    "tool_calls": "tool_calls",
    "function_call": "tool_calls",
    "content_filter": "content_filter",
    "abort": "cancelled",
    "error": "error",
}


def map_finish(reason: Any) -> FinishReason:
    return _FINISH.get(str(reason), "stop") if reason is not None else "stop"


def estimate_tokens(text: str) -> int:
    """A rough count, four characters per token, used only when a provider reports none."""
    return max(1, math.ceil(len(text) / 4)) if text else 0


def normalize_usage(raw: Mapping[str, Any] | None, *, reasoning_text: str = "") -> Usage | None:
    """Map OpenAI-style usage onto canonical usage, or return None when there is none."""
    if not raw:
        return None
    prompt = int(raw.get("prompt_tokens") or 0)
    completion = int(raw.get("completion_tokens") or 0)
    pdetails = cast(Json, raw.get("prompt_tokens_details") or {})
    cdetails = cast(Json, raw.get("completion_tokens_details") or {})
    cached = int(pdetails.get("cached_tokens") or 0)
    written = int(pdetails.get("cache_write_tokens") or pdetails.get("cache_creation_tokens") or 0)
    reasoning = cdetails.get("reasoning_tokens")
    if reasoning is None and reasoning_text:
        reasoning = estimate_tokens(reasoning_text)
    reasoning_tokens = min(int(reasoning or 0), completion)
    cached = min(cached, prompt)
    written = min(written, prompt - cached)
    return Usage(
        input_tokens=prompt,
        cached_input_tokens=cached,
        cache_write_tokens=written,
        output_tokens=completion,
        reasoning_tokens=reasoning_tokens,
    )


def usage_to_openai(usage: Usage) -> Json:
    out: Json = {
        "prompt_tokens": usage.input_tokens,
        "completion_tokens": usage.output_tokens,
        "total_tokens": usage.input_tokens + usage.output_tokens,
        "prompt_tokens_details": {"cached_tokens": usage.cached_input_tokens},
        "completion_tokens_details": {"reasoning_tokens": usage.reasoning_tokens},
    }
    return out


def _parse_logprobs(raw: Any) -> list[TokenLogprob] | None:
    if not isinstance(raw, dict):
        return None
    content = cast(Json, raw).get("content")
    if not isinstance(content, list):
        return None
    out: list[TokenLogprob] = []
    for item in cast(list[Json], content):
        top = [
            TopLogprob(token=str(t["token"]), logprob=float(t["logprob"]))
            for t in item.get("top_logprobs") or []
        ]
        out.append(TokenLogprob(token=str(item["token"]), logprob=float(item["logprob"]), top=top))
    return out


def parse_response(
    body: Mapping[str, Any], *, backend_id: str, catalog_model: str, origin_provider: str
) -> CanonicalResponse:
    choices = cast(list[Json], body.get("choices") or [])
    choice = choices[0] if choices else {}
    msg = cast(Json, choice.get("message") or {})
    parts: list[Part] = []
    reasoning_text = msg.get("reasoning") or msg.get("reasoning_content") or ""
    if reasoning_text:
        parts.append(
            ReasoningPart(
                origin_provider=origin_provider,
                origin_model=catalog_model,
                text=str(reasoning_text),
            )
        )
    content = msg.get("content")
    if isinstance(content, str) and content:
        parts.append(TextPart(text=content))
    calls = [
        ToolCall(
            id=str(c.get("id", "")),
            name=str(c["function"]["name"]),
            arguments=str(c["function"].get("arguments", "")),
        )
        for c in cast(list[Json], msg.get("tool_calls") or [])
    ]
    usage = normalize_usage(
        cast(Json | None, body.get("usage")), reasoning_text=str(reasoning_text)
    )
    if usage is None:
        text = "".join(p.text for p in parts if isinstance(p, TextPart))
        usage = Usage(input_tokens=0, output_tokens=estimate_tokens(text), estimated=True)
    return CanonicalResponse(
        id=str(body.get("id", "")),
        model=catalog_model,
        backend_id=backend_id,
        message=Message(role="assistant", parts=parts, tool_calls=calls),
        finish_reason=map_finish(choice.get("finish_reason")),
        usage=usage,
        provider_request_id=str(body.get("id")) if body.get("id") else None,
        logprobs=_parse_logprobs(choice.get("logprobs")),
        created=int(body["created"]) if isinstance(body.get("created"), int) else None,
    )


def render_logprobs(logprobs: list[TokenLogprob] | None) -> Json | None:
    if logprobs is None:
        return None
    return {
        "content": [
            {
                "token": lp.token,
                "logprob": lp.logprob,
                "bytes": list(lp.token.encode()),
                "top_logprobs": [
                    {"token": t.token, "logprob": t.logprob, "bytes": list(t.token.encode())}
                    for t in lp.top
                ],
            }
            for lp in logprobs
        ]
    }


def render_response(
    resp: CanonicalResponse, *, response_id: str, created: int, include_reasoning: bool = False
) -> Json:
    """Render a response for an OpenAI client, with reasoning text only for vLLM-like servers.

    Clients of the OpenAI format never see reasoning (design section 6.7), but
    a server that plays vLLM, which is what our fake does, returns it in
    `message.reasoning` the way vLLM does, so `include_reasoning` turns that on.
    """
    text = resp.message.text()
    message: Json = {
        "role": "assistant",
        "content": text if text or not resp.message.tool_calls else None,
        "refusal": None,
    }
    if include_reasoning:
        reasoning = "".join(
            p.text or "" for p in resp.message.parts if isinstance(p, ReasoningPart)
        )
        if reasoning:
            message["reasoning"] = reasoning
    if resp.message.tool_calls:
        message["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for c in resp.message.tool_calls
        ]
    return {
        "id": response_id,
        "object": "chat.completion",
        "created": created,
        "model": resp.model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "logprobs": render_logprobs(resp.logprobs),
                "finish_reason": resp.finish_reason
                if resp.finish_reason in ("stop", "length", "tool_calls", "content_filter")
                else "stop",
            }
        ],
        "usage": usage_to_openai(resp.usage),
    }


class OpenAIChunkParser:
    """Turns upstream `chat.completion.chunk` objects into canonical stream events."""

    def __init__(self, *, catalog_model: str) -> None:
        self.catalog_model = catalog_model
        self.started = False
        self.reasoning_text = ""

    def parse(self, chunk: Mapping[str, Any]) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        if not self.started:
            self.started = True
            events.append(
                StreamStart(
                    id=str(chunk.get("id", "")),
                    model=self.catalog_model,
                    provider_request_id=str(chunk.get("id") or "") or None,
                )
            )
        for choice in cast(list[Json], chunk.get("choices") or []):
            delta = cast(Json, choice.get("delta") or {})
            reasoning = delta.get("reasoning") or delta.get("reasoning_content")
            if reasoning:
                self.reasoning_text += str(reasoning)
                events.append(ReasoningDelta(text=str(reasoning)))
            if delta.get("content"):
                events.append(TextDelta(text=str(delta["content"])))
            for call in cast(list[Json], delta.get("tool_calls") or []):
                fn = cast(Json, call.get("function") or {})
                events.append(
                    ToolCallDelta(
                        index=int(call.get("index", 0)),
                        id=call.get("id"),
                        name=fn.get("name"),
                        arguments=str(fn.get("arguments") or ""),
                    )
                )
            if choice.get("finish_reason") is not None:
                events.append(Finish(finish_reason=map_finish(choice["finish_reason"])))
        usage = normalize_usage(
            cast(Json | None, chunk.get("usage")), reasoning_text=self.reasoning_text
        )
        if usage is not None:
            events.append(UsageEvent(usage=usage))
        return events


def _dumps(obj: Json) -> bytes:
    return jsonio.dumps(obj)


class OpenAIStreamEncoder:
    """Writes canonical stream events as OpenAI SSE chunks for a client."""

    def __init__(
        self,
        *,
        response_id: str,
        model: str,
        created: int,
        include_usage: bool,
        include_reasoning: bool = False,
        index: int = 0,
    ) -> None:
        self.response_id = response_id
        # Which choice this encoder writes, which is above 0 only for a request with `n`.
        self.index = index
        self.model = model
        self.created = created
        self.include_usage = include_usage
        self.include_reasoning = include_reasoning
        self._seen_tools: set[int] = set()
        self._started = False

    def _chunk(self, delta: Json, finish: str | None = None) -> bytes:
        body: Json = {
            "id": self.response_id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [
                {"index": self.index, "delta": delta, "logprobs": None, "finish_reason": finish}
            ],
        }
        return b"data: " + _dumps(body) + b"\n\n"

    def start(self) -> bytes:
        self._started = True
        return self._chunk({"role": "assistant", "content": ""})

    def encode(self, event: StreamEvent) -> list[bytes]:
        out: list[bytes] = []
        if not self._started and not isinstance(event, StreamStart):
            out.append(self.start())
        if isinstance(event, StreamStart):
            if not self._started:
                out.append(self.start())
        elif isinstance(event, TextDelta):
            out.append(self._chunk({"content": event.text}))
        elif isinstance(event, ReasoningDelta):
            if self.include_reasoning and event.text:
                out.append(self._chunk({"reasoning": event.text}))
        elif isinstance(event, ToolCallDelta):
            call: Json = {"index": event.index}
            if event.index not in self._seen_tools:
                self._seen_tools.add(event.index)
                call["id"] = event.id or f"call_{event.index}"
                call["type"] = "function"
                call["function"] = {"name": event.name or "", "arguments": event.arguments}
            else:
                call["function"] = {"arguments": event.arguments}
            out.append(self._chunk({"tool_calls": [call]}))
        elif isinstance(event, Finish):
            reason = (
                event.finish_reason
                if event.finish_reason in ("stop", "length", "tool_calls", "content_filter")
                else "stop"
            )
            out.append(self._chunk({}, reason))
        elif isinstance(event, StreamError):
            out.append(self.error(event.code, event.message))
        elif isinstance(event, UsageEvent) and self.include_usage:
            body: Json = {
                "id": self.response_id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
                "choices": [],
                "usage": usage_to_openai(event.usage),
            }
            out.append(b"data: " + _dumps(body) + b"\n\n")
        return out

    @staticmethod
    def done() -> bytes:
        return b"data: [DONE]\n\n"

    @staticmethod
    def error(code: str, message: str, kind: str = "api_error") -> bytes:
        body = {"error": {"message": message, "type": kind, "param": None, "code": code}}
        return b"data: " + _dumps(body) + b"\n\n"
