"""Folding a stream of events back into one response, for the ledger and for buffered cascades.

The accumulator also measures time to first token, which is the first text,
tool or reasoning delta, and estimates usage when a stream ends without its
usage chunk, marking it as estimated (design section 6.4).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from switchyard.core.types import (
    CanonicalResponse,
    Finish,
    FinishReason,
    Message,
    Part,
    ReasoningDelta,
    ReasoningPart,
    StreamEvent,
    StreamStart,
    TextDelta,
    TextPart,
    Timings,
    ToolCall,
    ToolCallDelta,
    Usage,
    UsageEvent,
)
from switchyard.providers.translate.openai_response import estimate_tokens


@dataclass
class _ToolBuffer:
    id: str = ""
    name: str = ""
    arguments: str = ""


@dataclass
class StreamAccumulator:
    model: str
    backend_id: str
    origin_provider: str = ""
    response_id: str = ""
    provider_request_id: str | None = None
    text: list[str] = field(default_factory=lambda: list[str]())
    reasoning: list[str] = field(default_factory=lambda: list[str]())
    signature: str | None = None
    tools: dict[int, _ToolBuffer] = field(default_factory=lambda: dict[int, _ToolBuffer]())
    finish_reason: FinishReason | None = None
    stop_sequence: str | None = None
    usage: Usage | None = None
    first_token_at: float | None = None
    content_events: int = 0
    transforms: list[str] = field(default_factory=lambda: list[str]())

    def add(self, event: StreamEvent, now: float) -> None:
        if isinstance(event, StreamStart):
            self.response_id = event.id
            self.provider_request_id = event.provider_request_id
            self.transforms = list(event.transforms)
            return
        if (
            isinstance(event, TextDelta | ToolCallDelta | ReasoningDelta)
            and self.first_token_at is None
        ):
            self.first_token_at = now
        if isinstance(event, TextDelta):
            self.text.append(event.text)
            self.content_events += 1
        elif isinstance(event, ReasoningDelta):
            if event.text:
                self.reasoning.append(event.text)
            if event.signature:
                self.signature = event.signature
        elif isinstance(event, ToolCallDelta):
            buf = self.tools.setdefault(event.index, _ToolBuffer())
            buf.id = event.id or buf.id
            buf.name = event.name or buf.name
            buf.arguments += event.arguments
            self.content_events += 1
        elif isinstance(event, Finish):
            self.finish_reason = event.finish_reason
            self.stop_sequence = event.stop_sequence
        elif isinstance(event, UsageEvent):
            self.usage = event.usage

    @property
    def full_text(self) -> str:
        return "".join(self.text)

    def output_estimate(self) -> int:
        tool_chars = "".join(t.name + t.arguments for t in self.tools.values())
        return estimate_tokens(self.full_text + tool_chars + "".join(self.reasoning))

    def final_usage(self, prompt_estimate: int) -> Usage:
        if self.usage is not None:
            return self.usage
        return Usage(
            input_tokens=prompt_estimate, output_tokens=self.output_estimate(), estimated=True
        )

    def response(
        self,
        *,
        prompt_estimate: int,
        started_at: float,
        ended_at: float,
        finish: FinishReason | None = None,
    ) -> CanonicalResponse:
        parts: list[Part] = []
        if self.reasoning or self.signature:
            opaque = {"signature": self.signature} if self.signature else None
            parts.append(
                ReasoningPart(
                    origin_provider=self.origin_provider,
                    origin_model=self.model,
                    text="".join(self.reasoning) or None,
                    opaque=opaque,
                )
            )
        if self.text:
            parts.append(TextPart(text=self.full_text))
        calls = [
            ToolCall(id=b.id, name=b.name, arguments=b.arguments)
            for _, b in sorted(self.tools.items())
        ]
        ttft = None if self.first_token_at is None else (self.first_token_at - started_at) * 1000.0
        return CanonicalResponse(
            id=self.response_id or "stream",
            model=self.model,
            backend_id=self.backend_id,
            message=Message(role="assistant", parts=parts, tool_calls=calls),
            finish_reason=finish or self.finish_reason or ("tool_calls" if calls else "stop"),
            usage=self.final_usage(prompt_estimate),
            timings=Timings(ttft_ms=ttft, total_ms=(ended_at - started_at) * 1000.0),
            provider_request_id=self.provider_request_id,
            stop_sequence=self.stop_sequence,
            transforms=self.transforms,
        )
