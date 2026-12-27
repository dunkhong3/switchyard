"""Exploration with exact propensities (M15, design section 7.9)."""

from __future__ import annotations

from collections import Counter

from support.requests import request, user
from support.routing import candidate, decision_input, router
from switchyard.context.sessions import Draw
from switchyard.core.config import PolicyConfig, ServingConfig
from switchyard.core.rng import request_rng
from switchyard.core.snapshot import Snapshot
from switchyard.routing.constraints import Limits
from switchyard.routing.engine import Router
from switchyard.routing.features import prompt_family
from switchyard.routing.predictors.base import LabelStats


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


# No guess meets the floor by itself, so the policy serves the best one, which is the dearest, and
# of the cheaper ones 'fake/mid' is the likeliest to earn the role.
ROLE = {"task": "qa", "family": prompt_family(request(user("Pick a model.")))}


def decide(r: Router, seed: int, **kw: object) -> tuple[str, float, bool, dict[str, object]]:
    req = request(user("Pick a model.")).model_copy(update={"request_id": f"req-{seed}"})
    inp = decision_input(req, CANDS, floor=0.85, task_hint="qa", **kw)  # type: ignore[arg-type]
    d = r.decide(inp, SNAP, request_rng(req.request_id, 7))
    return d.model, d.propensity, d.explored, d.trace["exploration"]


def pool(stats: LabelStats, **kw: object) -> tuple[list[str], str]:
    """The model that a session may try and the one that serves it otherwise."""
    trace = decide(router(CANDS, stats), 0, epsilon=0.1, **kw)[3]  # type: ignore[arg-type]
    return list(trace.get("pool", [])), str(trace.get("greedy"))  # type: ignore[call-overload]


def test_without_epsilon_every_decision_is_greedy_with_propensity_one() -> None:
    r = router(CANDS)  # type: ignore[arg-type]
    seen = {decide(r, i)[:3] for i in range(50)}
    assert len(seen) == 1
    _, propensity, explored = seen.pop()
    assert propensity == 1.0
    assert not explored


def test_logged_propensities_are_exact_and_match_how_often_each_model_is_chosen() -> None:
    r = router(CANDS)  # type: ignore[arg-type]
    eps, n = 0.1, 20_000
    picks: Counter[str] = Counter()
    logged: dict[str, float] = {}
    for i in range(n):
        model, propensity, explored, trace = decide(r, i, epsilon=eps)
        picks[model] += 1
        logged[model] = propensity
        assert (trace["pool"], trace["greedy"]) == (["fake/mid"], "fake/dear")
        assert explored == (model == "fake/mid")
    assert logged == {"fake/mid": eps, "fake/dear": 1 - eps}
    for model, chance in logged.items():
        assert abs(picks[model] / n - chance) < 4 * (chance * (1 - chance) / n) ** 0.5


def test_a_model_that_failed_its_trials_is_not_tried_again() -> None:
    stats = LabelStats()
    order: list[str] = []
    for trial in range(6):
        found, greedy = pool(stats)
        assert greedy == "fake/dear"
        if found:
            order.append(found[0])
            stats.add(model=found[0], label=0.0, session=f"s{trial}", **ROLE)
    # The likeliest is tried first, a failure makes another one likelier, and each fails twice.
    assert order[0] == "fake/mid"
    assert Counter(order) == {"fake/mid": 2, "fake/cheap": 2, "fake/poor": 2}
    assert pool(stats)[0] == []
    assert pool(stats, max_failures=3.0)[0] != []


def test_only_trials_end_after_failures_and_never_the_model_that_serves() -> None:
    """The model that serves a role takes the most sessions, so it is the first to collect any
    fixed number of failures, however good it is, and a dearer one would then take its place."""
    stats = LabelStats()
    for i in range(60):
        stats.add(model="fake/mid", label=float(i % 20 > 0), session=f"s{i}", **ROLE)
    # The cheaper one has failed the role once, so it is not likely to do it, but worth a trial.
    stats.add(model="fake/cheap", label=0.0, session="first", **ROLE)
    own = ServingConfig(proof="own", start=0.80)
    found, greedy = pool(stats, serving=own)
    assert greedy == "fake/mid"
    assert found == ["fake/cheap"]


def test_a_trial_never_costs_more_than_the_session_it_stands_in_for() -> None:
    stats = LabelStats()
    for i in range(20):
        stats.add(model="fake/cheap", label=1.0, session=f"s{i}", **ROLE)
    own = ServingConfig(proof="own", start=0.80)
    economy = PolicyConfig(type="economy")
    # Of the models that do not serve, two are dearer, and the last is cheaper but not likely.
    assert pool(stats, serving=own, policy=economy) == (["fake/poor"], "fake/cheap")
    for policy in ("quality", "fixed"):
        config = PolicyConfig(type=policy, model="fake/dear" if policy == "fixed" else None)  # type: ignore[arg-type]
        assert pool(stats, serving=own, policy=config)[0] == []


def test_a_cheaper_model_that_would_answer_late_is_not_worth_a_trial() -> None:
    slow = candidate(
        "fake/slow",
        input_per_mtok=0.1,
        output_per_mtok=0.2,
        tiers=[],
        quality_prior={"default": 0.90},
        latency_prior={"ttft_ms_p50": 60_000},
    )
    dear = candidate(
        "fake/dear",
        input_per_mtok=5.0,
        output_per_mtok=10.0,
        tiers=[],
        quality_prior={"default": 0.92},
    )
    req = request(user("Pick a model."))
    tried: list[object] = []
    for target_ms in (600_000, 20_000):
        limits = Limits(latency_slo_ms=target_ms)
        inp = decision_input(req, [slow, dear], floor=0.85, epsilon=0.1, limits=limits)
        found = router([slow, dear]).decide(inp, SNAP, request_rng("req", 7))
        tried.append(found.trace["exploration"].get("pool", []))
    assert tried == [["fake/slow"], []]


def test_the_same_request_explores_the_same_way_every_time() -> None:
    r = router(CANDS)  # type: ignore[arg-type]
    first = [decide(r, i, epsilon=0.1)[:3] for i in range(200)]
    again = [decide(r, i, epsilon=0.1)[:3] for i in range(200)]
    assert first == again
    assert {explored for _, _, explored in first} == {True, False}


def test_a_session_keeps_what_its_first_request_drew() -> None:
    """Regression test, since every request drew for itself, so a session changed models midway."""
    r = router(CANDS)  # type: ignore[arg-type]
    drew: Counter[bool] = Counter()
    for i in range(400):
        first = request(user("Pick a model.")).model_copy(update={"request_id": f"first-{i}"})
        inp = decision_input(first, CANDS, floor=0.85, epsilon=0.1)  # type: ignore[arg-type]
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
