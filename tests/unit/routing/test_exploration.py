"""Exploration with exact propensities (M15, design section 7.9)."""

from __future__ import annotations

from collections import Counter

from support.requests import request, user
from support.routing import candidate, decision_input, router
from switchyard.context.sessions import Draw
from switchyard.core.rng import request_rng
from switchyard.core.snapshot import Snapshot
from switchyard.routing.engine import Router


def priced(model: str, price_in: float, price_out: float, quality: float) -> object:
    return candidate(
        model,
        input_per_mtok=price_in,
        output_per_mtok=price_out,
        tiers=[],
        quality_prior={"default": quality},
    )


CANDS = [
    priced("fake/cheap", 0.1, 0.2, 0.90),
    priced("fake/mid", 1.0, 2.0, 0.91),
    priced("fake/dear", 5.0, 10.0, 0.92),
    priced("fake/poor", 0.05, 0.1, 0.40),
]
SNAP = Snapshot(taken_at="2026-12-02T00:00:00Z", lambda_=40.0, mu=0.5)


def decide(r: Router, seed: int, **kw: object) -> tuple[str, float, bool, dict[str, object]]:
    req = request(user("Pick a model.")).model_copy(update={"request_id": f"req-{seed}"})
    inp = decision_input(req, CANDS, floor=0.85, **kw)  # type: ignore[arg-type]
    d = r.decide(inp, SNAP, request_rng(req.request_id, 7))
    return d.model, d.propensity, d.explored, d.trace["exploration"]


def test_without_epsilon_every_decision_is_greedy_with_propensity_one() -> None:
    r = router(CANDS)  # type: ignore[arg-type]
    seen = {decide(r, i)[:3] for i in range(50)}
    assert len(seen) == 1
    _, propensity, explored = seen.pop()
    assert propensity == 1.0
    assert not explored


def test_logged_propensities_are_exact_and_match_how_often_each_model_is_chosen() -> None:
    r = router(CANDS)  # type: ignore[arg-type]
    eps, n = 0.05, 20_000
    picks: Counter[str] = Counter()
    logged: dict[str, float] = {}
    pool: list[str] = []
    greedy = ""
    for i in range(n):
        model, propensity, _, trace = decide(r, i, epsilon=eps, explore_budget_usd=1.0)
        picks[model] += 1
        logged[model] = propensity
        pool, greedy = list(trace["pool"]), str(trace["greedy"])  # type: ignore[call-overload]
    assert "fake/poor" not in pool
    k = len(pool)
    assert k == 3
    for model in pool:
        expected = (1 - eps) * (model == greedy) + eps / k
        assert abs(logged[model] - expected) < 1e-12
        assert abs(picks[model] / n - expected) < 4 * (expected * (1 - expected) / n) ** 0.5
    assert abs(sum(logged[m] for m in pool) - 1.0) < 1e-12


def test_a_spent_budget_keeps_exploration_to_models_no_dearer_than_the_greedy_one() -> None:
    r = router(CANDS)  # type: ignore[arg-type]
    for i in range(300):
        model, _, explored, trace = decide(r, i, epsilon=0.05, explore_budget_usd=0.0)
        greedy = str(trace["greedy"])
        assert float(trace["extra_cost_usd"]) == 0.0  # type: ignore[arg-type]
        if explored:
            assert model != greedy


def test_the_same_request_explores_the_same_way_every_time() -> None:
    r = router(CANDS)  # type: ignore[arg-type]
    first = [decide(r, i, epsilon=0.05, explore_budget_usd=1.0)[:3] for i in range(200)]
    again = [decide(r, i, epsilon=0.05, explore_budget_usd=1.0)[:3] for i in range(200)]
    assert first == again


def test_a_session_keeps_what_its_first_request_drew() -> None:
    """Regression test, since every request drew for itself, so a session changed models midway."""
    r = router(CANDS)  # type: ignore[arg-type]
    drew: Counter[bool] = Counter()
    for i in range(400):
        first = request(user("Pick a model.")).model_copy(update={"request_id": f"first-{i}"})
        inp = decision_input(first, CANDS, floor=0.85, epsilon=0.05, explore_budget_usd=1.0)  # type: ignore[arg-type]
        began = r.decide(inp, SNAP, request_rng(first.request_id, 7))
        assert began.draw is not None
        drew[began.explored] += 1
        for step in range(5):
            later = request(user("And now.")).model_copy(update={"request_id": f"{i}-{step}"})
            held = decision_input(later, CANDS, floor=0.85, draw=began.draw)  # type: ignore[arg-type]
            d = r.decide(held, SNAP, request_rng(later.request_id, 7))
            assert (d.model, d.explored, d.propensity) == (
                began.model,
                began.explored,
                began.propensity,
            )
            assert d.trace["exploration"]["held"] is True
    assert drew[True] > 0
    assert drew[False] > drew[True]


def test_a_session_leaves_the_model_it_tried_when_that_model_cannot_take_a_request() -> None:
    r = router(CANDS)  # type: ignore[arg-type]
    draw = Draw(0.06, ("fake/cheap", "fake/mid", "fake/dear"), "fake/cheap")
    req = request(user("Pick a model."))
    tried = r.decide(decision_input(req, CANDS, floor=0.85, draw=draw), SNAP)  # type: ignore[arg-type]
    assert (tried.model, tried.trace["exploration"]["greedy"]) == ("fake/cheap", "fake/dear")
    without = [c for c in CANDS if c.model != "fake/cheap"]  # type: ignore[attr-defined]
    d = r.decide(decision_input(req, without, floor=0.85, draw=draw), SNAP)  # type: ignore[arg-type]
    # Its policy serves it from here on, and so its share of the chance goes to the policy's pick.
    assert d.draw == Draw(0.04, ("fake/mid", "fake/dear"))
    assert (d.model, d.explored) == ("fake/dear", False)
    assert abs(d.propensity - (0.96 + 0.02)) < 1e-12
    again = r.decide(decision_input(req, CANDS, floor=0.85, draw=d.draw), SNAP)  # type: ignore[arg-type]
    assert (again.model, again.explored) == ("fake/dear", False)


def test_the_chances_of_a_session_s_models_add_up_to_one() -> None:
    draw = Draw(0.1, ("a", "b"), "a")
    for pick in ("a", "c"):
        assert abs(sum(draw.chance(m, pick) for m in ("a", "b", "c")) - 1.0) < 1e-12
    nothing = Draw(0.1, ("a",)).among(())
    assert nothing == Draw(0.0, ())
    assert nothing.chance("c", "c") == 1.0
