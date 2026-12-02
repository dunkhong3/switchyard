"""Off-policy estimators on synthetic logged data with known values (acceptance check of M15).

Each seed draws a small world of contexts and models with known mean rewards,
logs 3,000 decisions from an epsilon-greedy policy with exact propensities,
and estimates a different policy whose true value is computed exactly from
the world. The direct model of the doubly robust estimator is deliberately
wrong by up to 0.15, which that estimator must survive because the
propensities are exact.
"""

from __future__ import annotations

import numpy as np
import pytest

from switchyard.routing.offpolicy import doubly_robust, estimate_all, ips, snips

CONTEXTS, ARMS, N, SEEDS = 6, 3, 3_000, 200


def logged(seed: int, eps: float = 0.2) -> tuple[dict[str, np.ndarray], float]:
    rng = np.random.default_rng(seed)
    p_context = rng.dirichlet(np.ones(CONTEXTS))
    means = rng.uniform(0.1, 0.9, size=(CONTEXTS, ARMS))
    # The live policy is epsilon-greedy around a noisy belief about the means.
    belief = means + rng.normal(0.0, 0.15, size=means.shape)
    mu = np.full((CONTEXTS, ARMS), eps / ARMS)
    mu[np.arange(CONTEXTS), belief.argmax(axis=1)] += 1.0 - eps
    # The candidate is a softmax over a different noisy belief.
    other = means + rng.normal(0.0, 0.15, size=means.shape)
    pi = np.exp(8.0 * other)
    pi /= pi.sum(axis=1, keepdims=True)
    truth = float(np.sum(p_context[:, None] * pi * means))
    x = rng.choice(CONTEXTS, size=N, p=p_context)
    a = np.array([rng.choice(ARMS, p=mu[c]) for c in x])
    r = (rng.random(N) < means[x, a]).astype(float)
    q_hat = np.clip(means + rng.uniform(-0.15, 0.15, size=means.shape), 0.0, 1.0)
    data = {
        "rewards": r,
        "logged_p": mu[x, a],
        "target_p": pi[x, a],
        "q_logged": q_hat[x, a],
        "q_target": np.sum(pi[x] * q_hat[x], axis=1),
    }
    return data, truth


def test_each_estimators_interval_covers_the_truth_in_at_least_90_percent_of_seeds() -> None:
    covered = {"ips": 0, "snips": 0, "dr": 0}
    for seed in range(SEEDS):
        data, truth = logged(seed)
        for name, est in estimate_all(**data).items():  # type: ignore[arg-type]
            covered[name] += est.covers(truth)
    for name, hits in covered.items():
        assert hits / SEEDS >= 0.90, (name, hits)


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
