"""The canonical request and response model (design section 6.1).

Every inbound format is parsed into these types once, and every provider
adapter renders out of them, so N inbound formats and M providers need N plus
M translators. Leaf types are frozen, because a transform should build a new
value rather than edit one another stage may still hold.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Role = Literal["system", "developer", "user", "assistant", "tool"]
FinishReason = Literal["stop", "length", "tool_calls", "content_filter", "error", "cancelled"]
Inbound = Literal["openai_chat", "anthropic_messages"]
Sensitivity = Literal["public", "internal", "private"]

_FROZEN = ConfigDict(frozen=True, extra="forbid")


class TextPart(BaseModel):
    model_config = _FROZEN
    type: Literal["text"] = "text"
    text: str
    cache_breakpoint: bool = False
    cache_ttl: str | None = None


class ImagePart(BaseModel):
    model_config = _FROZEN
    type: Literal["image"] = "image"
    source: Literal["url", "base64"]
    media_type: str | None = None
    data: str
    detail: str | None = None


class ToolCall(BaseModel):
    model_config = _FROZEN
    id: str
    name: str
    arguments: str


class ToolResultPart(BaseModel):
    model_config = _FROZEN
    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    content: list[Annotated[TextPart | ImagePart, Field(discriminator="type")]]
    is_error: bool = False
    cache_breakpoint: bool = False


class ReasoningPart(BaseModel):
    model_config = _FROZEN
    type: Literal["reasoning"] = "reasoning"
    origin_provider: str
    origin_model: str
    text: str | None = None
    opaque: dict[str, Any] | None = None


Part = Annotated[TextPart | ImagePart | ToolResultPart | ReasoningPart, Field(discriminator="type")]


class SystemBlock(BaseModel):
    model_config = _FROZEN
    role: Literal["system", "developer"] = "system"
    parts: list[TextPart]


class Message(BaseModel):
    model_config = _FROZEN
    role: Role
    parts: list[Part] = Field(default_factory=lambda: list[Part]())
    tool_calls: list[ToolCall] = Field(default_factory=lambda: list[ToolCall]())
    name: str | None = None

    def text(self) -> str:
        """Join the message's text parts, which is what scorers and features read."""
        return "".join(p.text for p in self.parts if isinstance(p, TextPart))


class ToolSpec(BaseModel):
    model_config = _FROZEN
    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object"})
    strict: bool = False
    cache_breakpoint: bool = False


class ToolChoice(BaseModel):
    model_config = _FROZEN
    mode: Literal["auto", "none", "required", "tool"] = "auto"
    name: str | None = None
    disable_parallel: bool | None = None

    @classmethod
    def auto(cls) -> ToolChoice:
        return cls()

    @model_validator(mode="after")
    def _named_tool_needs_a_name(self) -> Self:
        if (self.mode == "tool") != (self.name is not None):
            raise ValueError("tool_choice names a tool exactly when its mode is 'tool'")
        return self


class ResponseFormat(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)
    type: Literal["text", "json_object", "json_schema"]
    name: str | None = None
    json_schema: dict[str, Any] | None = Field(default=None, alias="schema")
    strict: bool | None = None
    description: str | None = None


class ReasoningConfig(BaseModel):
    """What the client asked for about thinking, kept in its own terms so round trips are exact.

    `kind` records the shape the request used, which is an OpenAI effort, an
    Anthropic budget (`enabled`), adaptive thinking, or thinking switched off,
    and adapters map it onto what the target model accepts.
    """

    model_config = _FROZEN
    effort: str | None = None
    budget_tokens: int | None = None
    kind: Literal["enabled", "adaptive", "effort", "disabled", "between_tools"] = "effort"
    display: str | None = None

    @property
    def wants_reasoning(self) -> bool:
        return self.kind not in ("disabled", "between_tools")


class GenerationParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_output_tokens: int | None = None
    max_tokens_field: Literal["max_tokens", "max_completion_tokens"] | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    stop: list[str] = Field(default_factory=lambda: list[str]())
    stop_was_string: bool = False
    seed: int | None = None
    tool_choice: ToolChoice | None = None
    parallel_tool_calls: bool | None = None
    response_format: ResponseFormat | None = None
    reasoning: ReasoningConfig | None = None
    logprobs: int | None = None
    logprobs_requested: bool = False
    n: int = 1


class RoutingControls(BaseModel):
    """The `switchyard` request field and its headers (design section 5.3)."""

    model_config = ConfigDict(extra="forbid")
    policy: str | None = None
    task: str | None = None
    # The kind of work it is, such as 'planner', by which the router keeps its record. It ends up in
    # metrics and in the ledger, so it is a short name.
    role: str | None = Field(default=None, max_length=100)
    session_id: str | None = None
    quality_floor: float | None = Field(default=None, ge=0.0, le=1.0)
    reference_model: str | None = None
    quality_margin: float | None = None
    max_cost_usd: float | None = Field(default=None, ge=0.0)
    latency_slo_ms: int | None = Field(default=None, gt=0)
    sensitivity: Sensitivity | None = None
    allow_context_transform: bool | None = None
    cascade: Literal["auto", "off", "force"] | None = None
    cache: Literal["default", "off", "exact", "semantic"] | None = None
    lease_id: str | None = None
    approval_id: str | None = None
    approval_wait_s: int | None = Field(default=None, ge=0, le=300)
    dry_run: bool | None = None
    include_trace: bool | None = None
    tags: dict[str, str] = Field(default_factory=lambda: dict[str, str](), max_length=8)


class CacheHints(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str | None = None
    top_level_cache_control: dict[str, Any] | None = None
    retention: str | None = None


class CanonicalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str
    received_at: datetime
    app: str
    key_id: str
    inbound: Inbound
    requested_model: str
    system: list[SystemBlock] = Field(default_factory=lambda: list[SystemBlock]())
    messages: list[Message]
    tools: list[ToolSpec] = Field(default_factory=lambda: list[ToolSpec]())
    params: GenerationParams = Field(default_factory=GenerationParams)
    stream: bool = False
    stream_include_usage: bool = False
    controls: RoutingControls = Field(default_factory=RoutingControls)
    cache_hints: CacheHints = Field(default_factory=CacheHints)
    metadata: dict[str, str] = Field(default_factory=lambda: dict[str, str]())
    user: str | None = None
    extra: dict[str, Any] = Field(default_factory=lambda: dict[str, Any]())
    # The client's W3C trace headers, which traces join and which are never
    # stored, hashed or sent anywhere but upstream (design section 13.3).
    trace_context: dict[str, str] = Field(
        default_factory=lambda: dict[str, str](), exclude=True, repr=False
    )
    # The request this one is an extra answer to, when a client asked for `n` above
    # 1, which only the gateway sets and no parser reads from a body (section 5.1).
    sample_of: str | None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def _tool_results_match_calls(self) -> Self:
        check_tool_pairing(self.messages)
        return self


def check_tool_pairing(messages: list[Message]) -> None:
    """Enforce design section 6.1's tool invariants on a conversation.

    Every tool result must answer an earlier tool call, and the calls of an
    assistant turn must all be answered before any later turn begins, because
    no provider accepts a conversation that leaves a call open and moves on.
    Only the final assistant turn may still have open calls.
    """
    pending: set[str] = set()
    for message in messages:
        for part in message.parts:
            if isinstance(part, ToolResultPart):
                if part.tool_call_id not in pending:
                    raise ValueError(f"tool result {part.tool_call_id!r} has no earlier tool call")
                pending.discard(part.tool_call_id)
        if message.role == "tool":
            continue
        if pending:
            raise ValueError(f"tool calls {sorted(pending)} have no result before the next turn")
        pending.update(call.id for call in message.tool_calls)


class Usage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    input_tokens: int = Field(ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    cache_write_tokens: int = Field(default=0, ge=0)
    cache_write_ttl: str | None = None
    cache_write_1h_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    estimated: bool = False

    @model_validator(mode="after")
    def _invariants(self) -> Self:
        if self.cached_input_tokens + self.cache_write_tokens > self.input_tokens:
            raise ValueError("cached plus cache-write tokens cannot exceed input tokens")
        if self.cache_write_1h_tokens > self.cache_write_tokens:
            raise ValueError("one-hour cache writes cannot exceed all cache writes")
        if self.reasoning_tokens > self.output_tokens:
            raise ValueError("reasoning tokens cannot exceed output tokens")
        return self


class Timings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    queue_ms: float = 0.0
    ttft_ms: float | None = None
    total_ms: float = 0.0


class TopLogprob(BaseModel):
    model_config = _FROZEN
    token: str
    logprob: float


class TokenLogprob(BaseModel):
    model_config = _FROZEN
    token: str
    logprob: float
    top: list[TopLogprob] = Field(default_factory=lambda: list[TopLogprob]())


class CanonicalResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    model: str
    backend_id: str
    message: Message
    finish_reason: FinishReason
    usage: Usage
    timings: Timings = Field(default_factory=Timings)
    provider_request_id: str | None = None
    logprobs: list[TokenLogprob] | None = None
    created: int | None = None
    stop_sequence: str | None = None
    # What the adapter's translation lost on the way to the model, such as
    # 'schema_closed', which the ledger keeps with the attempt (design section 6.3).
    transforms: list[str] = Field(default_factory=lambda: list[str]())


class ModelCapabilities(BaseModel):
    """What a model can do, which always comes from the catalog and never from a runtime guess."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    context_window: int | None = None
    max_output_tokens: int | None = None
    tools: Literal["none", "single", "parallel"] | None = None
    structured_output: Literal["native", "tool_emulation", "prompt_only"] | None = None
    vision: bool | None = None
    reasoning: Literal["none", "effort", "budget"] | None = None
    # What keeps a model from thinking first, which is a `thinking` type for a Claude model and
    # the effort 'none' for one of OpenAI's, or None for a model that always thinks, as far as we
    # know, so it is asked for its lowest effort.
    reasoning_off: Literal["disabled", "between_tools", "none"] | None = None
    logprobs: bool | None = None
    prompt_cache: Literal["none", "automatic", "explicit"] | None = None
    streaming_usage: bool | None = None
    forced_tool_choice: bool | None = None
    # False for a model that accepts only its default temperature and top_p, which are dropped.
    sampling: bool | None = None
    mid_conversation_system: bool | None = None


# Stream events, which every adapter yields and every encoder consumes.


class TextDelta(BaseModel):
    model_config = _FROZEN
    kind: Literal["text"] = "text"
    text: str


class ToolCallDelta(BaseModel):
    model_config = _FROZEN
    kind: Literal["tool_call"] = "tool_call"
    index: int
    id: str | None = None
    name: str | None = None
    arguments: str = ""


class ReasoningDelta(BaseModel):
    model_config = _FROZEN
    kind: Literal["reasoning"] = "reasoning"
    text: str = ""
    signature: str | None = None
    redacted: str | None = None


class UsageEvent(BaseModel):
    model_config = _FROZEN
    kind: Literal["usage"] = "usage"
    usage: Usage


class Finish(BaseModel):
    model_config = _FROZEN
    kind: Literal["finish"] = "finish"
    finish_reason: FinishReason
    stop_sequence: str | None = None


class StreamError(BaseModel):
    model_config = _FROZEN
    kind: Literal["error"] = "error"
    code: str
    message: str


class StreamStart(BaseModel):
    model_config = _FROZEN
    kind: Literal["start"] = "start"
    id: str
    model: str
    provider_request_id: str | None = None
    # The translation losses of the request that opened the stream, as on a response.
    transforms: tuple[str, ...] = ()


StreamEvent = (
    StreamStart | TextDelta | ToolCallDelta | ReasoningDelta | UsageEvent | Finish | StreamError
)
