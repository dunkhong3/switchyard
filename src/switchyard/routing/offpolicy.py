"""Estimating how another policy would have done on logged traffic (design section 14.8).

Each logged decision gives a reward r, which is the label its answer got, the
propensity mu with which the live policy made its choice a, and the chance pi
that the candidate policy makes the same choice. The importance weight is
w = pi / mu, so a choice the candidate makes more often than the live policy
counts for more.

IPS, which is inverse propensity scoring, averages w r and is unbiased when
every propensity is exact. Self-normalized IPS divides by the sum of the
weights instead of their number, which trades a small bias for a much smaller
variance. The doubly robust estimator starts from a direct model of the
reward, here the router's own predicted quality, which gives the candidate's
expected reward q(pi), and corrects it with the weighted error of the direct
model on the logged choice, w (r - q(a)), so it stays unbiased when either
the propensities or the direct model is right.

Each estimate carries a 95% interval from the normal approximation, with the
delta method for the self-normalized one, and the effective sample size of
the weights, (sum w)^2 / sum w^2, which says how many logged decisions the
estimate is really worth.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

Z95 = 1.959963984540054


@dataclass(frozen=True)
class Estimate:
    name: str
    value: float
    low: float
    high: float
    n: int
    effective_n: float

    def covers(self, truth: float) -> bool:
        return self.low <= truth <= self.high

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "name": self.name,
            "value": self.value,
            "low": self.low,
            "high": self.high,
            "n": self.n,
            "effective_n": self.effective_n,
        }


def _arrays(*columns: Sequence[float]) -> list[np.ndarray]:
    arrays = [np.asarray(c, dtype=np.float64) for c in columns]
    n = len(arrays[0])
    if n == 0 or any(len(a) != n for a in arrays):
        raise ValueError("every column needs the same, non-zero number of logged decisions")
    return arrays


def _weights(logged_p: np.ndarray, target_p: np.ndarray) -> np.ndarray:
    if np.any(logged_p <= 0.0) or np.any(logged_p > 1.0):
        raise ValueError("a logged propensity must be in (0, 1]")
    return target_p / logged_p


def _effective(w: np.ndarray) -> float:
    total = float(np.sum(w * w))
    return float(np.sum(w)) ** 2 / total if total > 0 else 0.0


def _mean_interval(name: str, terms: np.ndarray, w: np.ndarray, z: float) -> Estimate:
    n = len(terms)
    value = float(np.mean(terms))
    se = float(np.std(terms, ddof=1)) / math.sqrt(n) if n > 1 else math.inf
    return Estimate(name, value, value - z * se, value + z * se, n, _effective(w))


def ips(
    rewards: Sequence[float],
    logged_p: Sequence[float],
    target_p: Sequence[float],
    z: float = Z95,
) -> Estimate:
    r, mu, pi = _arrays(rewards, logged_p, target_p)
    w = _weights(mu, pi)
    return _mean_interval("ips", w * r, w, z)


def snips(
    rewards: Sequence[float],
    logged_p: Sequence[float],
    target_p: Sequence[float],
    z: float = Z95,
) -> Estimate:
    r, mu, pi = _arrays(rewards, logged_p, target_p)
    w = _weights(mu, pi)
    total = float(np.sum(w))
    n = len(r)
    if total <= 0.0:
        return Estimate("snips", math.nan, -math.inf, math.inf, n, 0.0)
    value = float(np.sum(w * r)) / total
    se = math.sqrt(float(np.sum((w * (r - value)) ** 2))) / total
    return Estimate("snips", value, value - z * se, value + z * se, n, _effective(w))


def doubly_robust(
    rewards: Sequence[float],
    logged_p: Sequence[float],
    target_p: Sequence[float],
    q_logged: Sequence[float],
    q_target: Sequence[float],
    z: float = Z95,
) -> Estimate:
    """`q_logged` is the direct model's reward for the logged choice, and `q_target` its
    expected reward under the candidate, which is sum over a of pi(a | x) q(x, a)."""
    r, mu, pi, q_a, q_pi = _arrays(rewards, logged_p, target_p, q_logged, q_target)
    w = _weights(mu, pi)
    return _mean_interval("dr", q_pi + w * (r - q_a), w, z)


def estimate_all(
    rewards: Sequence[float],
    logged_p: Sequence[float],
    target_p: Sequence[float],
    q_logged: Sequence[float],
    q_target: Sequence[float],
) -> dict[str, Estimate]:
    return {
        "ips": ips(rewards, logged_p, target_p),
        "snips": snips(rewards, logged_p, target_p),
        "dr": doubly_robust(rewards, logged_p, target_p, q_logged, q_target),
    }
