"""The cache-write rule reproduces the design's thresholds (an acceptance check of M9)."""

from __future__ import annotations

import math

import pytest

from switchyard.context.cache_plan import (
    choose_ttl,
    expected_reuses,
    openai_cache_key,
    reuse_threshold,
    write_pays,
)


def test_the_thresholds_are_0_28_and_1_11() -> None:
    assert reuse_threshold(0.1, 1.25) == pytest.approx(0.2778, abs=1e-4)
    assert round(reuse_threshold(0.1, 1.25), 2) == 0.28
    assert reuse_threshold(0.1, 2.0) == pytest.approx(1.1111, abs=1e-4)
    assert round(reuse_threshold(0.1, 2.0), 2) == 1.11
    assert reuse_threshold(1.0, 2.0) == math.inf
    assert write_pays(0.3, 0.1, 1.25)
    assert not write_pays(0.25, 0.1, 1.25)
    assert write_pays(1.2, 0.1, 2.0)
    assert not write_pays(1.1, 0.1, 2.0)


def test_the_best_lifetime_follows_the_request_rate() -> None:
    writes = {"5m": 1.25, "1h": 2.0}
    # One request every 100 minutes outlives either lifetime.
    assert choose_ttl(0.01, 0.1, writes).ttl is None
    # One every ten minutes needs the hour, which six reuses pay for.
    assert choose_ttl(0.1, 0.1, writes).ttl == "1h"
    # One a minute keeps a five-minute entry alive, and its premium is lower.
    assert choose_ttl(1.0, 0.1, writes).ttl == "5m"
    assert choose_ttl(0.0, 0.1, writes).ttl is None
    assert expected_reuses(2.0, "5m") == pytest.approx(10.0)


def test_openai_keys_group_and_spread_busy_families() -> None:
    quiet = {openai_cache_key("app", "fam", seq, 10) for seq in range(10)}
    assert len(quiet) == 1
    busy = {openai_cache_key("app", "fam", seq, 46) for seq in range(10)}
    assert len(busy) == 4
    assert openai_cache_key("app", "fam", 0, 1) != openai_cache_key("other", "fam", 0, 1)
