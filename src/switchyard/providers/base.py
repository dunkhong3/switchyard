"""The adapter interface every provider implements (design section 6.2).

A `ProviderRequest` is a canonical request after context fitting, together
with the upstream model name, the cache plan and the output limit that the
budget reservation allows. Adapters raise only the upstream errors from
`core.errors`, so retries, fallbacks and breakers can treat every provider
alike.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal, Protocol

from switchyard.core.clock import Deadline
from switchyard.core.types import (
    CanonicalRequest,
    CanonicalResponse,
    ModelCapabilities,
    StreamEvent,
    StreamStart,
)

AdapterKind = Literal["openai_compat", "openai_responses", "anthropic", "fake"]
EVAL_METADATA_KEYS = (
    "eval_item_id",
    "eval_task",
    "eval_gold",
    "eval_repeat",
    "eval_choices",
    "eval_fault",
)


def with_transforms(response: CanonicalResponse, transforms: list[str]) -> CanonicalResponse:
    """A response that names the translation losses its request took (design section 6.3)."""
    return response.model_copy(update={"transforms": list(transforms)}) if transforms else response


def start_with_transforms(event: StreamEvent, transforms: list[str]) -> StreamEvent:
    """A stream's first event naming the same losses, and any other event unchanged."""
    if transforms and isinstance(event, StreamStart):
        return event.model_copy(update={"transforms": tuple(transforms)})
    return event


@dataclass(frozen=True, slots=True)
class CachePlan:
    """Where to put prompt-cache breakpoints and which key to send (design section 9.4)."""

    breakpoints: tuple[str, ...] = ()
    ttl: str | None = None
    automatic: bool = False
    cache_key: str | None = None


@dataclass(frozen=True, slots=True)
class ProviderRequest:
    request: CanonicalRequest
    catalog_model: str
    upstream_model: str
    max_output_tokens: int | None = None
    cache_plan: CachePlan | None = None
    eval_metadata: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    extra_headers: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    transforms: list[str] = field(default_factory=lambda: list[str]())


@dataclass(frozen=True, slots=True)
class HealthStatus:
    ok: bool
    detail: str = ""
    metrics: dict[str, Any] = field(default_factory=lambda: dict[str, Any]())


class ProviderAdapter(Protocol):
    id: str
    kind: AdapterKind

    async def complete(self, req: ProviderRequest, deadline: Deadline) -> CanonicalResponse: ...

    def stream(self, req: ProviderRequest, deadline: Deadline) -> AsyncIterator[StreamEvent]: ...

    async def health(self) -> HealthStatus: ...

    async def models(self) -> dict[str, date | None]: ...

    def capabilities(self, model: str) -> ModelCapabilities: ...

    async def count_tokens(self, req: ProviderRequest) -> int | None: ...

    async def aclose(self) -> None: ...


def eval_metadata_of(request: CanonicalRequest) -> dict[str, str]:
    """Pull the eval runner's planted-answer keys out of a request's metadata."""
    return {k: v for k, v in request.metadata.items() if k in EVAL_METADATA_KEYS}


def strip_eval_metadata(metadata: dict[str, str]) -> dict[str, str]:
    """Drop the eval keys, which real providers must never see."""
    return {k: v for k, v in metadata.items() if k not in EVAL_METADATA_KEYS}
