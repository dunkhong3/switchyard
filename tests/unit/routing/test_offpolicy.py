"""Off-policy estimators on synthetic logged data with known values (acceptance check of M15).

Each seed draws a small world of contexts and models with known mean rewards,
logs 3,000 decisions from an epsilon-greedy policy with exact propensities,
and estimates a different policy whose true value is computed exactly from
the world. The direct model of the doubly robust estimator is deliberately
wrong by up to 0.15, which that estimator must survive because the
propensities are exact.
"""

from __future__ import annotations

import pytest

from switchyard.routing.offpolicy import doubly_robust, estimate_all, ips, snips
from switchyard.sim.offpolicy import BAR, LOGGED, coverage, logged

N, SEEDS = LOGGED, 200


def test_each_estimators_interval_covers_the_truth_in_at_least_90_percent_of_seeds() -> None:
    found = coverage(SEEDS)["estimators"]
    assert set(found) == {"ips", "snips", "dr"}
    for name, cell in found.items():
        assert cell["coverage"] >= BAR, (name, cell)


def test_each_interval_covers_the_truth_and_counts_its_effective_sample() -> None:
    data, truth = logged(1)
    found = estimate_all(**data)  # type: ignore[arg-type]
    for est in found.values():
        assert est.covers(truth)
        assert est.low < est.value < est.high
        assert 0 < est.effective_n <= N
    # Self-normalizing and the direct model both narrow the interval.
    width = {name: est.high - est.low for name, est in found.items()}
    assert width["snips"] < width["ips"]
    assert width["dr"] < width["ips"]


def test_the_same_policy_reproduces_the_logged_average_exactly() -> None:
    rewards, logged_p = [1.0, 0.0, 1.0, 1.0], [0.5, 0.25, 1.0, 0.5]
    assert snips(rewards, logged_p, logged_p).value == pytest.approx(0.75)
    assert ips(rewards, logged_p, logged_p).value == pytest.approx(0.75)
    exact = doubly_robust(rewards, logged_p, logged_p, rewards, rewards)
    assert exact.value == pytest.approx(0.75)


def test_a_propensity_outside_zero_to_one_is_refused() -> None:
    with pytest.raises(ValueError, match="propensity"):
        ips([1.0], [0.0], [1.0])
    with pytest.raises(ValueError, match="same"):
        ips([1.0, 0.0], [0.5], [1.0, 1.0])
