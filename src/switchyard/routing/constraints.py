"""Hard constraints, which remove candidates that cannot or must not serve a request (design section 7.4).

The checks run cheapest first and each removed candidate gets exactly one
reason code, the first check it failed. A candidate is a model with the
backends that serve it, and some checks, such as privacy or an open circuit
breaker, remove single backends, so a model is removed only when none of
its backends is left.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from switchyard.context.estimates import with_margin
from switchyard.core.snapshot import Snapshot
from switchyard.core.toolargs import read_tool_arguments
from switchyard.core.types import CanonicalRequest, ReasoningPart
from switchyard.cost.catalog import CatalogEntry
from switchyard.routing.features import Features

REASON_CODES: tuple[str, ...] = (
    "not_allowed",
    "privacy",
    "unpriced",
    "capability_tools",
    "capability_schema",
    "capability_vision",
    "capability_reasoning",
    "reasoning_continuity",
    "tool_args_unparseable",
    "context_overflow",
    "unhealthy",
    "rate_limited",
    "asleep_too_slow",
    "over_cost_cap",
    "budget_exhausted",
)
LATENCY_CODES = frozenset({"rate_limited", "asleep_too_slow"})
# What keeps a model from a request for now, where every other code says that it may never have it.
PASSING_CODES = LATENCY_CODES | {"unhealthy", "over_cost_cap", "budget_exhausted"}


@dataclass(frozen=True)
class Backend:
    provider_id: str
    local: bool


@dataclass(frozen=True)
class Candidate:
    model: str
    entry: CatalogEntry
    backends: tuple[Backend, ...]

    @property
    def local(self) -> bool:
        return all(b.local for b in self.backends)


@dataclass(frozen=True)
class Limits:
    """The effective controls that constraints read, after request, key and app settings are merged."""

    sensitivity: str = "internal"
    allowed_providers: tuple[str, ...] | None = None
    key_models: tuple[str, ...] = ("*",)
    app_models: tuple[str, ...] = ("*",)
    lease_models: tuple[str, ...] = ("*",)
    reasoning_required: bool = False
    max_cost_usd: float = 0.25
    latency_slo_ms: int = 20_000
    budgets: tuple[str, ...] = ()
    local_only: bool = False


@dataclass(frozen=True)
class Estimates:
    """What the predictors expect a candidate to cost and how long it would take."""

    cost_usd: float
    latency_p50_ms: float
    output_reserve: int
    # The same latency with no backend asleep, when it differs (design section 10.8).
    awake_latency_p50_ms: float | None = None


@dataclass
class Outcome:
    feasible: list[Candidate] = field(default_factory=lambda: list[Candidate]())
    eliminated: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    transforms: dict[str, list[str]] = field(default_factory=lambda: dict[str, list[str]]())


def _allowed(model: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatchcase(model, p) for p in patterns)


def lost_reasoning(req: CanonicalRequest) -> bool:
    """Whether the last tool-calling assistant turn had reasoning that an Anthropic upstream would drop."""
    for message in reversed(req.messages):
        if message.role == "assistant" and message.tool_calls:
            parts = [p for p in message.parts if isinstance(p, ReasoningPart)]
            return bool(parts) and all(p.origin_provider != "anthropic" for p in parts)
    return False


def unreadable_tool_arguments(req: CanonicalRequest) -> bool:
    return any(
        read_tool_arguments(call.arguments)[0] is None
        for message in req.messages
        for call in message.tool_calls
    )


def check(
    candidate: Candidate,
    req: CanonicalRequest,
    features: Features,
    limits: Limits,
    snapshot: Snapshot,
    estimates: Estimates,
    *,
    skip: frozenset[str] = frozenset(),
) -> tuple[str | None, Candidate, list[str]]:
    """The first failing reason code or None, the candidate with only its usable backends, and its transforms."""
    caps = candidate.entry.capabilities
    transforms: list[str] = []
    backends = candidate.backends
    model = candidate.model
    if not (
        _allowed(model, limits.key_models)
        and _allowed(model, limits.app_models)
        and _allowed(model, limits.lease_models)
    ):
        return "not_allowed", candidate, transforms
    if limits.sensitivity == "private" or limits.local_only:
        backends = tuple(b for b in backends if b.local)
    elif limits.sensitivity == "internal" and limits.allowed_providers is not None:
        backends = tuple(
            b for b in backends if b.local or b.provider_id in limits.allowed_providers
        )
    if not backends:
        return "privacy", candidate, transforms
    if not candidate.entry.price.priced and any(not b.local for b in backends):
        return "unpriced", candidate, transforms
    if features.has_tools and (
        caps.tools == "none" or (req.params.parallel_tool_calls is True and caps.tools == "single")
    ):
        return "capability_tools", candidate, transforms
    if features.strict_schema and caps.structured_output == "prompt_only":
        return "capability_schema", candidate, transforms
    if features.has_images and caps.vision is False:
        return "capability_vision", candidate, transforms
    if features.reasoning_requested and caps.reasoning == "none":
        if limits.reasoning_required:
            return "capability_reasoning", candidate, transforms
        transforms.append("reasoning_disabled")
    anthropic = candidate.entry.provider_family == "anthropic"
    if (
        anthropic
        and features.reasoning_requested
        and features.turn_kind == "tool_followup"
        and lost_reasoning(req)
    ):
        return "reasoning_continuity", candidate, transforms
    if anthropic and unreadable_tool_arguments(req):
        return "tool_args_unparseable", candidate, transforms
    window = caps.context_window
    tokens = features.input_tokens.get(model, 0)
    if window is not None and with_margin(tokens) + estimates.output_reserve > window:
        return "context_overflow", candidate, transforms
    states = {b: snapshot.backend(b.provider_id, model) for b in backends}
    backends = tuple(b for b in backends if states[b].healthy and states[b].breaker != "open")
    if not backends:
        return "unhealthy", candidate, transforms
    slo_s = limits.latency_slo_ms / 1000.0
    if "rate_limited" not in skip:
        backends = tuple(b for b in backends if states[b].rate_wait_s <= slo_s)
        if not backends:
            return "rate_limited", candidate, transforms
    if "asleep_too_slow" not in skip:
        awake_ms = (
            estimates.awake_latency_p50_ms
            if estimates.awake_latency_p50_ms is not None
            else estimates.latency_p50_ms
        )
        backends = tuple(
            b
            for b in backends
            if not states[b].asleep or states[b].wake_s + awake_ms / 1000.0 <= slo_s
        )
        if not backends:
            return "asleep_too_slow", candidate, transforms
    if "over_cost_cap" not in skip and estimates.cost_usd > limits.max_cost_usd:
        return "over_cost_cap", candidate, transforms
    if estimates.cost_usd > 0 and any(b in snapshot.budgets_exhausted for b in limits.budgets):
        return "budget_exhausted", candidate, transforms
    return None, replace(candidate, backends=backends), transforms


def apply(
    candidates: Sequence[Candidate],
    req: CanonicalRequest,
    features: Features,
    limits: Limits,
    snapshot: Snapshot,
    estimates: dict[str, Estimates],
    *,
    skip: frozenset[str] = frozenset(),
) -> Outcome:
    outcome = Outcome()
    for candidate in candidates:
        reason, kept, transforms = check(
            candidate, req, features, limits, snapshot, estimates[candidate.model], skip=skip
        )
        if reason is None:
            outcome.feasible.append(kept)
            if transforms:
                outcome.transforms[candidate.model] = transforms
        else:
            outcome.eliminated[candidate.model] = reason
    return outcome
