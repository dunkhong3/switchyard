from __future__ import annotations

import numpy as np
import pytest

from switchyard.evals.router_eval import (
    apgr,
    cpt,
    ece,
    evaluate,
    gate,
    ladder_route,
    pgr_curve,
    route,
    task_ceiling,
    tune_ladder,
)


def test_apgr_rewards_sending_the_right_items_first() -> None:
    weak = np.array([0.0, 0.0, 1.0, 1.0])
    strong = np.array([1.0, 1.0, 1.0, 1.0])
    # The two items only the strong model gets right come first, so the gap is
    # closed once half the calls go to it.
    perfect = apgr(np.array([1.0, 1.0, 0.0, 0.0]), weak, strong)
    backwards = apgr(np.array([0.0, 0.0, 1.0, 1.0]), weak, strong)
    assert perfect > 0.7 > 0.3 > backwards
    curve = pgr_curve(np.array([1.0, 1.0, 0.0, 0.0]), weak, strong)
    assert (curve[0], curve[50], curve[-1]) == (0.0, 1.0, 1.0)
    # With four items, 38% of calls already rounds to two of them.
    assert cpt(curve, 0.8) == pytest.approx(0.38)
    assert cpt(np.zeros(101), 0.5) is None
    assert pgr_curve(np.zeros(2), np.ones(2), np.ones(2))[0] == 1.0


def test_the_task_ceiling_is_what_task_knowledge_alone_can_reach() -> None:
    rng = np.random.default_rng(1)
    tasks = ["easy"] * 200 + ["hard"] * 200
    weak = np.concatenate([rng.random(200) < 0.9, rng.random(200) < 0.2]).astype(float)
    strong = np.concatenate([rng.random(200) < 0.95, rng.random(200) < 0.9]).astype(float)
    ceiling = task_ceiling(tasks, weak, strong)
    noise = apgr(rng.random(400), weak, strong)
    assert ceiling > noise
    assert 0.5 < ceiling < 1.0


def test_ece_is_zero_when_predictions_match_rates() -> None:
    pred = np.array([0.25] * 4 + [0.75] * 4)
    y = np.array([1, 0, 0, 0, 1, 1, 1, 0], dtype=float)
    assert ece(pred, y, bins=2) == pytest.approx(0.0)
    assert ece(np.array([0.9] * 4), np.zeros(4), bins=1) == pytest.approx(0.9)
    assert ece(np.array([]), np.array([])) == 0.0


def test_routing_offline_uses_the_gateways_policies() -> None:
    q = np.array([[0.9, 0.95], [0.3, 0.9]])
    s = np.zeros_like(q)
    cost = np.array([0.0, 0.01])
    assert route(q, s, cost, policy="economy", floor=0.85).tolist() == [0, 1]
    assert route(q, s, cost, lam=1.0, floor=0.0).tolist() == [1, 1]
    assert route(q, s, cost, lam=100.0, floor=0.0).tolist() == [0, 0]
    per_item = np.array([[0.0, 0.01], [0.0, 1.0]])
    assert route(q, s, per_item, lam=1.0, floor=0.0).tolist() == [1, 0]
    assert ladder_route(q, cost, {0: 0.8}, 0.85).tolist() == [0, 1]


def synthetic(n: int = 400) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(3)
    tasks = ["easy"] * (n // 2) + ["hard"] * (n // 2)
    p_weak = np.array([0.9 if t == "easy" else 0.2 for t in tasks])
    labels = np.stack([rng.random(n) < p_weak, rng.random(n) < 0.95], axis=1).astype(float)
    costs = np.stack([np.zeros(n), np.full(n, 0.01)], axis=1)
    q = np.stack([p_weak, np.full(n, 0.95)], axis=1)
    return q, labels, costs, tasks


def test_evaluate_reports_every_metric() -> None:
    q, labels, costs, tasks = synthetic()
    report = evaluate(q, labels, costs, ["weak", "strong"], tasks=tasks, resamples=200)
    assert (report.weak, report.strong) == ("weak", "strong")
    assert report.apgr.low <= report.apgr.estimate <= report.apgr.high
    assert report.ceiling == pytest.approx(report.apgr.estimate, abs=0.02)
    assert report.ece["strong"] < 0.05
    assert report.oracle[1] >= max(v[1] for v in report.singles.values())
    assert report.cost_to_reach["95%"] is not None
    assert set(report.as_dict()) >= {"apgr", "ece", "brier", "curve", "oracle", "apgr_task_ceiling"}


def test_ladder_thresholds_and_the_promotion_gate() -> None:
    q, labels, costs, tasks = synthetic()
    thresholds = tune_ladder(q, labels, costs, costs, ["weak", "strong"], lam=10.0)
    assert set(thresholds) == {"weak"}
    report = evaluate(q, labels, costs, ["weak", "strong"], tasks=tasks, resamples=200)
    # Live knows nothing, misses the floor and so sends everything to the strong model.
    live = (np.tile([0.5, 0.9], (len(q), 1)), np.full_like(q, 0.3))
    verdict = gate((q, np.zeros_like(q)), live, labels, costs, costs, report, lam=40.0)
    assert verdict.passed, verdict.reasons
    assert verdict.matched_lambda is not None
    assert verdict.savings_at_app_lambda.estimate > 0
    bad = evaluate(q[:, ::-1], labels, costs, ["weak", "strong"], tasks=tasks, resamples=200)
    worse = gate((q[:, ::-1], np.zeros_like(q)), live, labels, costs, costs, bad, lam=40.0)
    assert not worse.passed
    # A live router that costs nothing cannot be beaten on cost by one that pays for quality.
    free = (np.tile([0.5, 0.5], (len(q), 1)), np.full_like(q, 0.3))
    assert not gate((q, np.zeros_like(q)), free, labels, costs, costs, report, lam=40.0).passed


def test_the_gate_holds_a_router_back_when_no_item_has_every_label() -> None:
    # Regression: a model that answered nothing left no test item with a label from every
    # model, and the gate crashed on the empty comparison instead of holding the router back.
    q, labels, costs, tasks = synthetic()
    report = evaluate(q, labels, costs, ["weak", "strong"], tasks=tasks, resamples=200)
    missing = np.full((len(q), 1), np.nan)
    q3, labels3, costs3 = (
        np.hstack([a, b]) for a, b in ((q, missing + 0.9), (labels, missing), (costs, missing))
    )
    live = (np.tile([0.5, 0.9, 0.9], (len(q), 1)), np.full_like(q3, 0.3))
    verdict = gate((q3, np.zeros_like(q3)), live, labels3, costs3, costs3, report, lam=40.0)
    assert not verdict.passed
    assert verdict.matched_lambda is None
    assert "no test item has a label from every model" in verdict.reasons[-1]


def test_the_gate_holds_a_router_back_when_no_item_separates_the_models() -> None:
    # Regression: the bootstrap promoted a router on the few items that every model had
    # answered, which every model passed, so any router matched live there at no cost.
    q, labels, costs, tasks = synthetic()
    easy = np.ones_like(labels)
    report = evaluate(q, easy, costs, ["weak", "strong"], tasks=tasks, resamples=200)
    live = (np.tile([0.5, 0.9], (len(q), 1)), np.full_like(q, 0.3))
    verdict = gate((q, np.zeros_like(q)), live, easy, costs, costs, report, lam=40.0)
    assert not verdict.passed
    assert any("separate the models" in r for r in verdict.reasons)
