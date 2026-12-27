from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pytest

from support.requests import request, user
from switchyard.core.config import PolicyConfig, RuleConfig
from switchyard.routing.features import extract
from switchyard.routing.policies.simple import (
    Choice,
    FloorUnmet,
    Scored,
    Serving,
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
    assert utility(scored, Serving(0.5)).ranking[0] == expected


def test_floors_are_checked_on_the_lower_bound() -> None:
    # The mean passes the floor, but with this much uncertainty the bound does not.
    shaky = s("shaky", 0.90, 0.001, std=0.10)
    sure = s("sure", 0.86, 0.005)
    choice = utility([shaky, sure], Serving(0.85))
    assert choice.ranking == ["sure", "shaky"]
    assert choice.reasons == ["highest_utility", "floor_met"]


def test_ties_break_by_cost_then_model_id() -> None:
    a, b, c = s("b-model", 0.9, 0.002), s("a-model", 0.9, 0.002), s("c-model", 0.9, 0.001)
    # Equal utility at a lambda of zero, so the cheaper one wins, then the lower ID.
    assert utility([a, b, c], Serving(0.5)).ranking == ["c-model", "a-model", "b-model"]
    assert utility([a, b], Serving(0.5)).ranking == utility([b, a], Serving(0.5)).ranking


def test_no_candidate_meets_the_floor() -> None:
    weak = [s("x", 0.6, 0.001), s("y", 0.7, 0.01)]
    choice = utility(weak, Serving(0.85))
    assert choice.ranking[0] == "y"
    assert choice.degraded == "floor_unmet"
    assert "floor_unmet" in choice.reasons
    with pytest.raises(FloorUnmet):
        utility(weak, Serving(0.85, strict=True))


def test_economy_takes_the_cheapest_that_meets_the_floor() -> None:
    scored = [s("tiny", 0.70, 0.0001), s("mid", 0.88, 0.001), s("big", 0.97, 0.02)]
    assert economy(scored, Serving(0.85)).ranking[:2] == ["mid", "big"]
    assert economy(scored, Serving(0.5)).ranking[0] == "tiny"


def labelled(model: str, q: float, cost: float, *, std: float = 0.0) -> Scored:
    """A model with labels of its own on the role, where one built by `s` has none."""
    return replace(s(model, q, cost, std=std), own=3.0)


def test_economy_counts_lateness_as_money() -> None:
    # A free local model that would answer late costs what its lateness is worth, so a hosted
    # one that is on time is the cheaper of the two once the queue is long enough.
    hosted = s("hosted", 0.90, 0.004)
    for late, expected in ((0.0, "local"), (0.003, "local"), (0.005, "hosted")):
        local = replace(s("local", 0.90, 0.0), late_usd=late)
        assert economy([hosted, local], Serving(0.85)).ranking[0] == expected


def test_a_floor_that_only_the_catalog_s_guess_clears_is_no_proof() -> None:
    guess, proved = s("guess", 0.92, 0.001), labelled("proved", 0.90, 0.02)
    assert economy([guess, proved], Serving(0.85)).ranking[0] == "guess"
    choice = economy([guess, proved], Serving(0.85, own=True, start=0.80))
    assert (choice.ranking, choice.reasons) == (
        ["proved", "guess"],
        ["cheapest_meeting_floor", "floor_met"],
    )
    # Its labels prove nothing either while their lower bound is under the floor.
    unsure = labelled("unsure", 0.90, 0.001, std=0.1)
    choice = economy([unsure, proved], Serving(0.85, own=True, start=0.80))
    assert choice.ranking[0] == "proved"


@pytest.mark.parametrize(("policy", "first"), [(economy, "mid"), (utility, "big")])
def test_until_a_model_is_proved_the_likely_ones_serve_in_the_policy_s_order(
    policy: Callable[..., Choice], first: str
) -> None:
    scored = [s("tiny", 0.70, 0.0001), s("mid", 0.82, 0.001), s("big", 0.94, 0.02)]
    choice = policy(scored, Serving(0.85, own=True, start=0.80))
    assert choice.ranking == [first, "big" if first == "mid" else "mid", "tiny"]
    assert choice.reasons[1] == "floor_likely"
    assert choice.degraded == "floor_unproved"
    # When none is even likely, the best guess serves, as it does without a start.
    for start in (0.95, None):
        choice = policy(scored, Serving(0.96, own=True, start=start))
        assert (choice.ranking[0], choice.degraded) == ("big", "floor_unmet")


BESIDE = Serving(0.85, own=True, start=0.80, below=0.06)


def test_a_cheaper_likely_model_goes_ahead_of_a_dearer_one_that_is_proved() -> None:
    """Regression test for v1.2.0, whose proved models went ahead of the likely ones, so a dearer
    model that had proved itself first kept a role from every cheaper one that came later."""
    late, proved = s("late", 0.82, 0.001), labelled("proved", 0.95, 0.004)
    before = economy([late, proved], replace(BESIDE, below=None))
    assert (before.ranking[0], before.degraded) == ("proved", None)
    now = economy([late, proved], BESIDE)
    assert (now.ranking[0], now.reasons[1], now.degraded) == (
        "late",
        "floor_likely",
        "floor_unproved",
    )
    # Once the cheaper one has failed often enough not to be likely, the proved one serves again.
    failed = economy([labelled("late", 0.70, 0.001), proved], BESIDE)
    assert (failed.ranking[0], failed.degraded) == ("proved", None)


def test_the_reference_model_serves_until_its_own_labels_rule_the_floor_out() -> None:
    dear = s("dear", 0.92, 0.02)
    # Failures of other roles took its estimate under the start, but say nothing about this one.
    # Its own record does not either, while its upper bound still reaches the floor, or while it is
    # so short that one failure would be enough.
    unlucky = replace(labelled("ref", 0.52, 0.004, std=0.20), own=1.0, failures=1.0)
    unsure = labelled("ref", 0.76, 0.004, std=0.10)
    for reference in (s("ref", 0.76, 0.004), unsure, unlucky):
        rule = BESIDE.beside(reference, [reference, dear])
        choice = economy([reference, dear], rule)
        assert (choice.ranking, choice.reasons[1], choice.degraded) == (
            ["ref", "dear"],
            "reference_model",
            "floor_unproved",
        )
        assert rule.reference == "ref"
    ruled_out = BESIDE.beside(labelled("ref", 0.76, 0.004, std=0.05), [dear])
    assert ruled_out.reference is None


def test_no_guess_leads_past_the_price_of_a_reference_model_that_is_ruled_out() -> None:
    """Regression test for v1.2.0, which climbed to the next dearer guess each time that a model
    had failed the role, up to the dearest, when no model reached the floor."""
    reference = labelled("ref", 0.75, 0.004)
    cheap, near = labelled("cheap", 0.60, 0.0005), s("near", 0.70, 0.001)
    dear, dearest = s("dear", 0.88, 0.01), s("dearest", 0.94, 0.04)
    scored = [cheap, near, reference, dear, dearest]
    assert economy(scored, replace(BESIDE, below=None)).ranking[0] == "dear"
    choice = economy(scored, BESIDE.beside(reference, scored))
    # The floor drops to 0.69, which is 0.06 under the reference model, and the header still says
    # that the app's own floor is not met.
    assert choice.ranking == ["near", "ref", "dear", "dearest", "cheap"]
    assert (choice.reasons[1], choice.degraded) == ("floor_lowered", "floor_unmet")


def test_a_floor_that_dropped_lets_no_dear_guess_back_in_while_a_cheaper_model_can_serve() -> None:
    # At this price of a dollar the policy 'balanced' would pay for the dear guess if it counted.
    lam = 10.0
    reference = replace(s("ref", 0.75, 0.004, lam=lam), own=20.0)
    near, dear = s("near", 0.70, 0.001, lam=lam), s("dear", 0.90, 0.010, lam=lam)
    assert dear.utility > reference.utility > near.utility
    scored = [near, reference, dear]
    choice = utility(scored, BESIDE.beside(reference, scored))
    assert (choice.ranking, choice.degraded) == (["ref", "near", "dear"], "floor_unmet")
    # While the reference model is out and nothing cheaper comes near it, the guess is all there is.
    poor = labelled("poor", 0.40, 0.0005)
    for policy in (economy, utility):
        choice = policy([poor, dear], BESIDE.beside(reference, [poor, dear]))
        assert choice.ranking == ["dear", "poor"]
        assert (choice.reasons[1], choice.degraded) == ("floor_lowered", "floor_unmet")


def test_a_dearer_model_with_labels_of_its_own_keeps_the_floor_where_it_is() -> None:
    reference, guess = labelled("ref", 0.75, 0.004), s("guess", 0.94, 0.008)
    proved = labelled("proved", 0.95, 0.01)
    likely = labelled("likely", 0.90, 0.01, std=0.10)
    for dearer, degraded in ((proved, None), (likely, "floor_unproved")):
        scored = [reference, guess, dearer]
        rule = BESIDE.beside(reference, scored)
        assert not rule.lowered
        choice = economy(scored, rule)
        assert (choice.ranking[0], choice.degraded) == (dearer.model, degraded)
        # The guess comes next, should that model fail to answer, and the reference model last.
        assert choice.ranking[1:] == ["guess", "ref"]


def test_a_cheaper_guess_still_counts_after_the_reference_model_is_ruled_out() -> None:
    reference, late = labelled("ref", 0.75, 0.004), s("late", 0.82, 0.001)
    rule = BESIDE.beside(reference, [reference, late])
    choice = economy([reference, late], rule)
    assert (choice.ranking[0], choice.reasons[1]) == ("late", "floor_likely")
    assert not rule.lowered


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
