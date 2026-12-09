"""Each reason code removes a candidate exactly when it should (the first acceptance check of M5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from support.requests import request, user
from support.routing import candidate
from switchyard.core.snapshot import BackendState, Snapshot
from switchyard.core.types import (
    CanonicalRequest,
    GenerationParams,
    ImagePart,
    Message,
    ReasoningConfig,
    ReasoningPart,
    ResponseFormat,
    TextPart,
    ToolCall,
    ToolResultPart,
    ToolSpec,
)
from switchyard.cost.catalog import load_catalog
from switchyard.routing.constraints import (
    REASON_CODES,
    Backend,
    Candidate,
    Estimates,
    Limits,
    apply,
    check,
)
from switchyard.routing.features import extract

SNAP = Snapshot(taken_at="2026-11-30T00:00:00Z")
CHEAP = Estimates(cost_usd=0.001, latency_p50_ms=500.0, output_reserve=100)


def run(
    c: Candidate,
    req: CanonicalRequest | None = None,
    *,
    limits: Limits | None = None,
    snapshot: Snapshot = SNAP,
    estimates: Estimates = CHEAP,
    tokens: int = 100,
    skip: frozenset[str] = frozenset(),
) -> tuple[str | None, list[str]]:
    req = req or request()
    limits = limits or Limits()
    features = extract(req, input_tokens={c.model: tokens}, sensitivity=limits.sensitivity)
    reason, _, transforms = check(c, req, features, limits, snapshot, estimates, skip=skip)
    return reason, transforms


def snap(model: str, **state: Any) -> Snapshot:
    return Snapshot(
        taken_at="2026-11-30T00:00:00Z",
        backends={Snapshot.backend_key("p1", model): BackendState(**state)},
    )


def caps(**values: Any) -> dict[str, Any]:
    return {"capabilities": values}


def tool_request(**params: Any) -> CanonicalRequest:
    return request(
        user("weather in paris"),
        tools=[ToolSpec(name="weather")],
        params=GenerationParams(**params),
    )


def test_every_code_is_known_and_ordered_cheapest_first() -> None:
    assert REASON_CODES[0] == "not_allowed"
    assert REASON_CODES[-1] == "budget_exhausted"
    assert len(set(REASON_CODES)) == 15


def test_not_allowed_by_key_or_app() -> None:
    assert run(candidate("fake/a"), limits=Limits(key_models=("fake/a*",)))[0] is None
    assert run(candidate("fake/b"), limits=Limits(key_models=("fake/a*",)))[0] == "not_allowed"
    assert run(candidate("fake/b"), limits=Limits(app_models=("fake/a",)))[0] == "not_allowed"


def test_privacy_keeps_private_requests_local() -> None:
    private = Limits(sensitivity="private")
    assert run(candidate("fake/local", local=True), limits=private)[0] is None
    assert run(candidate("fake/api"), limits=private)[0] == "privacy"
    assert run(candidate("fake/api"), limits=Limits(local_only=True))[0] == "privacy"
    internal = Limits(sensitivity="internal", allowed_providers=("p1",))
    assert run(candidate("fake/api", providers=("p1",)), limits=internal)[0] is None
    assert run(candidate("fake/api", providers=("p2",)), limits=internal)[0] == "privacy"
    assert run(candidate("fake/local", local=True, providers=("p2",)), limits=internal)[0] is None
    public = Limits(sensitivity="public", allowed_providers=("p1",))
    assert run(candidate("fake/api", providers=("p2",)), limits=public)[0] is None


def test_unpriced_paid_models_are_removed_but_local_ones_are_not() -> None:
    unpriced: dict[str, Any] = {"input_per_mtok": None, "output_per_mtok": None, "tiers": []}
    assert run(candidate("fake/api", **unpriced))[0] == "unpriced"
    assert run(candidate("fake/local", local=True, **unpriced))[0] is None


def test_tool_capability() -> None:
    assert (
        run(candidate("fake/none", **caps(tools="none")), tool_request())[0] == "capability_tools"
    )
    assert run(candidate("fake/none", **caps(tools="none")), request())[0] is None
    single = candidate("fake/single", **caps(tools="single"))
    assert run(single, tool_request())[0] is None
    assert run(single, tool_request(parallel_tool_calls=True))[0] == "capability_tools"
    assert run(candidate("fake/unknown"), tool_request(parallel_tool_calls=True))[0] is None


def test_openai_models_take_tool_requests_through_the_responses_api() -> None:
    # Their catalog entries once left tool support unknown while Chat Completions refused
    # their function tools, and then said none, which kept every tool request away from
    # them. The Responses API takes their tools, in parallel, so the catalog says so.
    real = load_catalog(Path(__file__).resolve().parents[3] / "catalog" / "models.yaml")
    for model in ("gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"):
        entry = real.entries[f"openai/{model}"]
        openai = Candidate(f"openai/{model}", entry, (Backend("openai", False),))
        assert entry.capabilities.tools == "parallel", model
        assert run(openai, tool_request(parallel_tool_calls=True))[0] is None, model
        assert run(openai, request())[0] is None


def test_strict_schema_needs_more_than_prompting() -> None:
    strict = request(
        params=GenerationParams(
            response_format=ResponseFormat(
                type="json_schema", json_schema={"type": "object"}, strict=True
            )
        )
    )
    loose = request(params=GenerationParams(response_format=ResponseFormat(type="json_object")))
    prompt_only = candidate("fake/p", **caps(structured_output="prompt_only"))
    assert run(prompt_only, strict)[0] == "capability_schema"
    assert run(prompt_only, loose)[0] is None
    assert run(candidate("fake/n", **caps(structured_output="native")), strict)[0] is None


def test_images_need_vision() -> None:
    image = request(
        Message(role="user", parts=[ImagePart(source="url", data="https://example.test/a.png")])
    )
    assert run(candidate("fake/blind", **caps(vision=False)), image)[0] == "capability_vision"
    assert run(candidate("fake/eyes", **caps(vision=True)), image)[0] is None
    assert run(candidate("fake/blind", **caps(vision=False)))[0] is None


def test_reasoning_is_dropped_unless_the_app_requires_it() -> None:
    thinking = request(
        params=GenerationParams(reasoning=ReasoningConfig(kind="effort", effort="high"))
    )
    plain = candidate("fake/plain", **caps(reasoning="none"))
    assert run(plain, thinking) == (None, ["reasoning_disabled"])
    assert run(plain, thinking, limits=Limits(reasoning_required=True))[0] == "capability_reasoning"
    assert run(candidate("fake/r", **caps(reasoning="effort")), thinking) == (None, [])


def tool_loop(
    reasoning_origin: str | None, arguments: str = '{"city": "paris"}'
) -> CanonicalRequest:
    parts: list[Any] = [TextPart(text="checking")]
    if reasoning_origin is not None:
        parts.insert(
            0, ReasoningPart(origin_provider=reasoning_origin, origin_model="m", text="hmm")
        )
    return request(
        user("weather in paris"),
        Message(
            role="assistant",
            parts=parts,
            tool_calls=[ToolCall(id="c1", name="weather", arguments=arguments)],
        ),
        Message(
            role="tool", parts=[ToolResultPart(tool_call_id="c1", content=[TextPart(text="sunny")])]
        ),
        tools=[ToolSpec(name="weather")],
        params=GenerationParams(reasoning=ReasoningConfig(kind="adaptive")),
    )


def test_reasoning_continuity_only_for_anthropic_with_dropped_reasoning() -> None:
    claude = candidate("fake/claude", provider_family="anthropic")
    assert run(claude, tool_loop("openai"))[0] == "reasoning_continuity"
    assert run(claude, tool_loop("anthropic"))[0] is None
    assert run(claude, tool_loop(None))[0] is None
    assert run(candidate("fake/other"), tool_loop("openai"))[0] is None


def test_unreadable_tool_arguments_block_anthropic_only() -> None:
    claude = candidate("fake/claude", provider_family="anthropic")
    assert run(claude, tool_loop(None, arguments="[1, 2"))[0] == "tool_args_unparseable"
    assert run(claude, tool_loop(None, arguments='{"city": "paris"'))[0] is None
    assert run(candidate("fake/other"), tool_loop(None, arguments="[1, 2"))[0] is None


def test_context_overflow_counts_the_margin_and_the_output_reserve() -> None:
    small = candidate("fake/small-window", **caps(context_window=1_000))
    # 900 tokens plus 2% plus 64, plus 100 reserved for output, is 1,082.
    assert run(small, tokens=900)[0] == "context_overflow"
    # 800 tokens plus 16 plus 64 plus 100 is 980, which fits.
    assert run(small, tokens=800)[0] is None
    assert run(candidate("fake/unknown-window"), tokens=10**7)[0] is None


def test_open_breakers_and_down_backends_are_unhealthy() -> None:
    c = candidate("fake/m")
    assert run(c, snapshot=snap("fake/m", breaker="open"))[0] == "unhealthy"
    assert run(c, snapshot=snap("fake/m", healthy=False))[0] == "unhealthy"
    assert run(c, snapshot=snap("fake/m", breaker="half_open"))[0] is None
    two = candidate("fake/m", providers=("p1", "p2"))
    reason, kept, _ = check(
        two,
        request(),
        extract(request(), input_tokens={}, sensitivity="internal"),
        Limits(),
        snap("fake/m", breaker="open"),
        CHEAP,
    )
    assert reason is None
    assert [b.provider_id for b in kept.backends] == ["p2"]


def test_rate_limited_when_the_bucket_cannot_admit_within_the_target() -> None:
    c = candidate("fake/m")
    assert run(c, snapshot=snap("fake/m", rate_wait_s=30.0))[0] == "rate_limited"
    assert run(c, snapshot=snap("fake/m", rate_wait_s=1.0))[0] is None
    assert (
        run(c, snapshot=snap("fake/m", rate_wait_s=30.0), skip=frozenset({"rate_limited"}))[0]
        is None
    )


def test_asleep_models_that_cannot_wake_in_time() -> None:
    c = candidate("fake/m", local=True)
    assert run(c, snapshot=snap("fake/m", asleep=True, wake_s=30.0))[0] == "asleep_too_slow"
    assert run(c, snapshot=snap("fake/m", asleep=True, wake_s=2.0))[0] is None


def test_over_cost_cap() -> None:
    c = candidate("fake/m")
    dear = Estimates(cost_usd=1.0, latency_p50_ms=500.0, output_reserve=100)
    assert run(c, estimates=dear)[0] == "over_cost_cap"
    assert run(c, estimates=dear, limits=Limits(max_cost_usd=2.0))[0] is None
    assert run(c, estimates=dear, skip=frozenset({"over_cost_cap"}))[0] is None


def test_spent_budgets_remove_only_models_that_cost_money() -> None:
    spent = Snapshot(taken_at="2026-11-30T00:00:00Z", budgets_exhausted=("app:x",))
    limits = Limits(budgets=("app:x",))
    assert run(candidate("fake/m"), limits=limits, snapshot=spent)[0] == "budget_exhausted"
    free = Estimates(cost_usd=0.0, latency_p50_ms=500.0, output_reserve=100)
    assert run(candidate("fake/m"), limits=limits, snapshot=spent, estimates=free)[0] is None
    assert run(candidate("fake/m"), limits=Limits(budgets=("app:y",)), snapshot=spent)[0] is None


def test_the_first_failing_check_names_the_reason() -> None:
    c = candidate("fake/b", **caps(tools="none"))
    # Both 'not_allowed' and 'capability_tools' apply, and the earlier one wins.
    assert run(c, tool_request(), limits=Limits(key_models=("fake/a",)))[0] == "not_allowed"


@pytest.mark.parametrize("n", [1, 3])
def test_apply_splits_feasible_from_eliminated(n: int) -> None:
    good = [candidate(f"fake/ok{i}") for i in range(n)]
    bad = candidate("fake/blind", **caps(vision=False))
    image = request(
        Message(role="user", parts=[ImagePart(source="url", data="https://example.test/a.png")])
    )
    features = extract(image, input_tokens={}, sensitivity="internal")
    estimates = {c.model: CHEAP for c in [*good, bad]}
    outcome = apply([*good, bad], image, features, Limits(), SNAP, estimates)
    assert [c.model for c in outcome.feasible] == [c.model for c in good]
    assert outcome.eliminated == {"fake/blind": "capability_vision"}
