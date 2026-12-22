"""Statistics against reference values (an acceptance check of M6).

The Wilson values match the published `statsmodels` values for 8 of 10 and
0 of 10 and SciPy's independent Wilson interval elsewhere, the McNemar
p-value is the exact binomial sum worked by hand, and the sample sizes are
the ones design section 14.6 quotes.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import binomtest

from switchyard.evals.stats import (
    chance_above,
    holm,
    mcnemar_exact,
    mcnemar_sample_size,
    non_inferior,
    paired_bootstrap,
    wilson,
)


def test_wilson_matches_reference_values() -> None:
    w = wilson(8, 10)
    assert (w.low, w.high) == pytest.approx((0.4901625, 0.9433178), abs=1e-6)
    zero = wilson(0, 10)
    assert (zero.low, zero.high) == pytest.approx((0.0, 0.2775328), abs=1e-6)
    # SciPy's own Wilson interval is an independent implementation to check against.
    for k, n in ((470, 500), (1, 3), (37, 60), (59, 60)):
        ref = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
        ours = wilson(k, n)
        assert (ours.low, ours.high) == pytest.approx((ref.low, ref.high), abs=1e-9)
    assert wilson(0, 0).high == 1.0
    assert w.contains(0.8)
    with pytest.raises(ValueError):
        wilson(11, 10)


def test_mcnemar_exact_is_the_binomial_tail_on_discordant_pairs() -> None:
    # Ten items only the first model got right and two only the second did:
    # p = 2 x P(X <= 2) for X ~ Binomial(12, 0.5) = 2 x 79 / 4096.
    a = [True] * 10 + [False] * 2 + [True] * 5 + [False] * 3
    b = [False] * 10 + [True] * 2 + [True] * 5 + [False] * 3
    assert mcnemar_exact(a, b) == pytest.approx(2 * 79 / 4096)
    assert mcnemar_exact([True, False], [True, False]) == 1.0
    with pytest.raises(ValueError):
        mcnemar_exact([True], [True, False])


def test_holm_adjusts_in_the_given_order() -> None:
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm([]) == []


def test_paired_bootstrap_is_seeded_and_centred_on_the_mean_difference() -> None:
    a = [1.0] * 70 + [0.0] * 30
    b = [1.0] * 60 + [0.0] * 40
    first = paired_bootstrap(a, b, resamples=2_000, seed=3)
    assert first == paired_bootstrap(a, b, resamples=2_000, seed=3)
    assert first.estimate == pytest.approx(0.10)
    assert first.low < 0.10 < first.high
    same = paired_bootstrap(a, a, resamples=500)
    assert (same.low, same.high) == (0.0, 0.0)
    with pytest.raises(ValueError):
        paired_bootstrap([], [])


def test_non_inferiority_uses_the_upper_bound_of_the_loss() -> None:
    live = [1.0] * 90 + [0.0] * 10
    equal, bound = non_inferior(live, live)
    assert equal
    assert bound == 0.0
    worse = [1.0] * 80 + [0.0] * 20
    ok, bound = non_inferior(live, worse, resamples=2_000)
    assert not ok
    assert bound > 0.01


def test_sample_sizes_match_the_design() -> None:
    assert mcnemar_sample_size(0.15, 0.05) == 469
    assert mcnemar_sample_size(0.15, 0.03) == 1306
    with pytest.raises(ValueError):
        mcnemar_sample_size(0.001, 0.5)


def test_the_chance_of_being_above_counts_a_tie_as_half() -> None:
    assert chance_above([3, 4], [1, 2]).estimate == 1.0
    assert chance_above([1, 2], [3, 4]).estimate == 0.0
    assert chance_above([1, 2, 3], [1, 2, 3]).estimate == 0.5
    # Of the four pairs, 2 is above 1 twice, and it ties with 2 twice.
    assert chance_above([2, 2], [1, 2]).estimate == 0.75
    with pytest.raises(ValueError, match="non-empty"):
        chance_above([], [1.0])


def test_the_chance_of_being_above_has_an_interval_that_covers_the_truth() -> None:
    rng = np.random.default_rng(11)
    # Two normal samples one standard deviation apart, where the true chance is 0.76.
    truth, covered = 0.7602, 0
    for seed in range(60):
        a, b = rng.normal(1.0, 1.0, 40), rng.normal(0.0, 1.0, 40)
        covered += chance_above(a.tolist(), b.tolist(), resamples=2_000, seed=seed).contains(truth)
    assert covered >= 51
