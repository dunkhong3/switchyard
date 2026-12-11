"""How often the off-policy estimators' intervals cover a known truth (M15, ADR 0025).

Each seed draws a small world of contexts and models with known mean rewards,
logs decisions from an epsilon-greedy policy with exact propensities, and
estimates a different policy whose true value is computed exactly from the
world. The direct model of the doubly robust estimator is deliberately wrong
by up to 0.15, which that estimator must survive because the propensities
are exact. `coverage` runs every seed and reports, for each estimator, the
share of seeds whose 95% interval covered the truth and the mean width of
those intervals, which `switchyard sim offpolicy` prints as a summary.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from switchyard.routing.offpolicy import estimate_all

CONTEXTS, ARMS, LOGGED = 6, 3, 3_000
# The share of seeds whose interval must cover the truth, which is M15's acceptance check.
BAR = 0.90


def logged(
    seed: int, eps: float = 0.2, n: int = LOGGED
) -> tuple[dict[str, npt.NDArray[np.float64]], float]:
    """One world's logged decisions and the true value of the policy they are used to judge."""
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
    x = rng.choice(CONTEXTS, size=n, p=p_context)
    a = np.array([rng.choice(ARMS, p=mu[c]) for c in x])
    r = (rng.random(n) < means[x, a]).astype(float)
    q_hat = np.clip(means + rng.uniform(-0.15, 0.15, size=means.shape), 0.0, 1.0)
    data = {
        "rewards": r,
        "logged_p": mu[x, a],
        "target_p": pi[x, a],
        "q_logged": q_hat[x, a],
        "q_target": np.sum(pi[x] * q_hat[x], axis=1),
    }
    return data, truth


def coverage(seeds: int = 200) -> dict[str, Any]:
    """Each estimator's share of seeds whose interval covered the truth, and its mean width."""
    covered: dict[str, int] = {}
    widths: dict[str, float] = {}
    for seed in range(seeds):
        data, truth = logged(seed)
        for name, est in estimate_all(**data).items():  # type: ignore[arg-type]
            covered[name] = covered.get(name, 0) + int(est.covers(truth))
            widths[name] = widths.get(name, 0.0) + (est.high - est.low)
    return {
        "experiment": "offpolicy",
        "status": "simulated",
        "seeds": seeds,
        "logged_per_seed": LOGGED,
        "bar": BAR,
        "estimators": {
            name: {"coverage": covered[name] / seeds, "mean_width": widths[name] / seeds}
            for name in covered
        },
    }
