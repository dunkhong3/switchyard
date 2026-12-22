"""The statistics every eval report uses (design sections 14.6 and 22.1).

Acceptance rates get Wilson intervals, which stay inside 0 and 1 and behave
well for small samples. Two models answering the same items are compared
pairwise, with a bootstrap for differences in quality and cost and with
McNemar's exact test for right-or-wrong outcomes, which looks only at the
items where the two models disagree. Two groups that share no items are
compared by the chance that a value of one is above a value of the other.
Holm's method keeps the chance of any
false finding at 5% when many comparisons are made at once.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats as sps

Z95 = 1.959963984540054


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high


def wilson(successes: int, n: int, z: float = Z95) -> Interval:
    """The Wilson score interval for a proportion, which is the default for acceptability."""
    if n <= 0:
        return Interval(0.0, 0.0, 1.0)
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return Interval(p, max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> float:
    """The two-sided exact p-value that two models are equally often right on the same items."""
    if len(a) != len(b):
        raise ValueError("paired outcomes must have the same length")
    only_a = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    only_b = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    n = only_a + only_b
    if n == 0:
        return 1.0
    return float(min(1.0, 2.0 * sps.binom.cdf(min(only_a, only_b), n, 0.5)))


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the order given."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    *,
    resamples: int = 10_000,
    seed: int = 7,
    level: float = 0.95,
) -> Interval:
    """The mean of a minus b over the same items, with a percentile bootstrap interval."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.shape != y.shape or x.size == 0:
        raise ValueError("paired samples must be non-empty and the same length")
    diff = x - y
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(resamples, diff.size))
    means = diff[idx].mean(axis=1)
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(means, [tail, 1.0 - tail])
    return Interval(float(diff.mean()), float(low), float(high))


def chance_above(
    a: Sequence[float],
    b: Sequence[float],
    *,
    resamples: int = 10_000,
    seed: int = 7,
    level: float = 0.95,
) -> Interval:
    """The chance that a value of `a` is above a value of `b`, a tie counting half, so that one
    half says the two look alike, with a percentile bootstrap interval over both samples."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.size == 0 or y.size == 0:
        raise ValueError("both samples must be non-empty")
    wins = (x[:, None] > y[None, :]) + 0.5 * (x[:, None] == y[None, :])
    rng = np.random.default_rng(seed)
    # How often each value is drawn, which is what drawing with replacement comes down to.
    from_a = rng.multinomial(x.size, np.full(x.size, 1.0 / x.size), size=resamples)
    from_b = rng.multinomial(y.size, np.full(y.size, 1.0 / y.size), size=resamples)
    chances = ((from_a @ wins) * from_b).sum(axis=1) / (x.size * y.size)
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(chances, [tail, 1.0 - tail])
    return Interval(float(wins.mean()), float(low), float(high))


def non_inferior(
    live: Sequence[float],
    candidate: Sequence[float],
    *,
    delta: float = 0.01,
    resamples: int = 10_000,
    seed: int = 7,
) -> tuple[bool, float]:
    """Whether the one-sided 95% upper bound of live minus candidate quality is at most delta."""
    interval = paired_bootstrap(live, candidate, resamples=resamples, seed=seed, level=0.90)
    return interval.high <= delta, interval.high


def mcnemar_sample_size(
    discordant: float, difference: float, *, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Paired items needed to detect a difference with McNemar's test (design section 22.1)."""
    if not 0 < difference * difference < discordant:
        raise ValueError(
            "the difference must be smaller than the square root of the discordant share"
        )
    za = float(sps.norm.ppf(1 - alpha / 2))
    zb = float(sps.norm.ppf(power))
    top = za * math.sqrt(discordant) + zb * math.sqrt(discordant - difference * difference)
    return math.ceil(top * top / (difference * difference))
