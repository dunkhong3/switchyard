from __future__ import annotations

import pytest

from support.requests import request, user
from switchyard.core.config import PolicyConfig, RuleConfig
from switchyard.routing.features import extract
from switchyard.routing.policies.simple import (
    FloorUnmet,
    Scored,
    economy,
    first_rule,
    fixed,
    quality,
    rule_matches,
    utility,
)


def s(model: str, q: float, cost: float, *, std: float = 0.0, lam: float = 0.0) -> Scored:
    return Scored(
        model=model,
        q=q,
        q_std=std,
        q_lcb=q - std,
        support=10,
        cost_usd=cost,
        latency_p90_ms=1_000,
        overshoot=0.0,
        utility=q - lam * cost,
    )


@pytest.mark.parametrize(
    ("lam", "expected"),
    [(1, "strong"), (10, "strong"), (16, "strong"), (17, "cheap"), (40, "cheap"), (1_000, "cheap")],
)
def test_utility_picks_the_expected_model_across_lambda(lam: float, expected: str) -> None:
    # The strong model is 0.15 better for 0.009 more, so they cross at a lambda of 16.7.
    scored = [s("cheap", 0.80, 0.001, lam=lam), s("strong", 0.95, 0.010, lam=lam)]
    assert utility(scored, floor=0.5, strict=False).ranking[0] == expected


def test_floors_are_checked_on_the_lower_bound() -> None:
    # The mean passes the floor, but with this much uncertainty the bound does not.
    shaky = s("shaky", 0.90, 0.001, std=0.10)
    sure = s("sure", 0.86, 0.005)
    choice = utility([shaky, sure], floor=0.85, strict=False)
    assert choice.ranking == ["sure", "shaky"]
    assert choice.reasons == ["highest_utility", "floor_met"]


def test_ties_break_by_cost_then_model_id() -> None:
    a, b, c = s("b-model", 0.9, 0.002), s("a-model", 0.9, 0.002), s("c-model", 0.9, 0.001)
    # Equal utility at a lambda of zero, so the cheaper one wins, then the lower ID.
    assert utility([a, b, c], floor=0.5, strict=False).ranking == ["c-model", "a-model", "b-model"]
    assert (
        utility([a, b], floor=0.5, strict=False).ranking
        == utility([b, a], floor=0.5, strict=False).ranking
    )


def test_no_candidate_meets_the_floor() -> None:
    weak = [s("x", 0.6, 0.001), s("y", 0.7, 0.01)]
    choice = utility(weak, floor=0.85, strict=False)
    assert choice.ranking[0] == "y"
    assert choice.degraded == "floor_unmet"
    assert "floor_unmet" in choice.reasons
    with pytest.raises(FloorUnmet):
        utility(weak, floor=0.85, strict=True)


def test_economy_takes_the_cheapest_that_meets_the_floor() -> None:
    scored = [s("tiny", 0.70, 0.0001), s("mid", 0.88, 0.001), s("big", 0.97, 0.02)]
    assert economy(scored, floor=0.85, strict=False).ranking[:2] == ["mid", "big"]
    assert economy(scored, floor=0.5, strict=False).ranking[0] == "tiny"


def test_quality_takes_the_best_whatever_it_costs() -> None:
    scored = [s("tiny", 0.70, 0.0001), s("big", 0.97, 0.02)]
    assert quality(scored).ranking == ["big", "tiny"]


def test_fixed_uses_its_fallbacks_when_the_model_was_removed() -> None:
    policy = PolicyConfig(type="fixed", model="a", fallbacks=["b", "c"])
    assert fixed(policy, [s("a", 0.9, 0), s("c", 0.9, 0)]).ranking == ["a", "c"]
    fallback = fixed(policy, [s("b", 0.9, 0), s("c", 0.9, 0)])
    assert fallback.ranking == ["b", "c"]
    assert fallback.reasons == ["fixed_fallback"]


def test_rules_match_on_request_features() -> None:
    req = request(user("Summarize this report please"), tags={"team": "ops"})
    feats = extract(req, input_tokens={"m": 500}, sensitivity="internal")
    feats = type(feats)(**{**feats.__dict__, "task": "summarize"})
    assert rule_matches({"task": "summarize"}, feats)
    assert rule_matches({"task": ["code", "summarize"], "tools": False}, feats)
    assert rule_matches(
        {"tags": {"team": "ops"}, "min_input_tokens": 100, "max_input_tokens": 600}, feats
    )
    assert not rule_matches({"max_input_tokens": 100}, feats)
    assert not rule_matches({"app": "other"}, feats)
    with pytest.raises(ValueError, match="unknown rule keys"):
        rule_matches({"colour": "blue"}, feats)
    rules = [
        RuleConfig(when={"task": "code"}, model="x"),
        RuleConfig(when={"task": "summarize"}, policy="economy"),
    ]
    found = first_rule(rules, feats)
    assert found is not None
    assert found.policy == "economy"
