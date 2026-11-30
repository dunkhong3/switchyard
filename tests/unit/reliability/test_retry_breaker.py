from __future__ import annotations

import random

import pytest

from switchyard.core.clock import ManualClock
from switchyard.reliability.breaker import BreakerSettings, CircuitBreaker
from switchyard.reliability.retry import RetryBudget, backoff_s, retry_delay


def test_full_jitter_stays_within_the_cap() -> None:
    rng = random.Random(1)
    for attempt in range(8):
        for _ in range(200):
            delay = backoff_s(attempt, rng)
            assert 0.0 <= delay <= min(5.0, 0.2 * 2**attempt)


def test_retry_budget_refills_by_a_tenth_per_request() -> None:
    budget = RetryBudget(ratio=0.1, capacity=2.0, tokens=2.0)
    assert budget.try_spend()
    assert budget.try_spend()
    assert not budget.try_spend()
    for _ in range(9):
        budget.on_request()
    assert not budget.try_spend()
    budget.on_request()
    assert budget.try_spend()
    for _ in range(100):
        budget.on_request()
    assert budget.tokens == 2.0


def test_retry_after_wins_when_it_fits() -> None:
    rng = random.Random(2)
    assert retry_delay(0, rng, retry_after_s=3.0, remaining_s=10.0) == 3.0
    assert retry_delay(0, rng, retry_after_s=30.0, remaining_s=10.0) is None
    delay = retry_delay(1, rng, retry_after_s=None, remaining_s=10.0)
    assert delay is not None
    assert delay <= 0.4
    assert retry_delay(5, rng, retry_after_s=None, remaining_s=0.0) is None


def breaker(clock: ManualClock) -> CircuitBreaker:
    return CircuitBreaker(clock, BreakerSettings())


def test_consecutive_failures_open_then_half_open_then_close() -> None:
    clock = ManualClock()
    b = breaker(clock)
    for _ in range(4):
        b.record_failure()
    assert b.current_state() == "closed"
    b.record_failure()
    assert b.current_state() == "open"
    assert not b.allow()
    assert b.gauge == 2
    clock.advance(29.9)
    assert not b.allow()
    clock.advance(0.2)
    assert b.current_state() == "half_open"
    assert b.allow()
    assert not b.allow()
    b.record_success()
    assert b.current_state() == "closed"
    assert b.gauge == 0


def test_repeated_trips_double_up_to_five_minutes() -> None:
    clock = ManualClock()
    b = breaker(clock)
    for _ in range(5):
        b.record_failure()
    assert b.open_for_s == 30
    for expected in (60, 120, 240, 300, 300):
        clock.advance(b.open_for_s)
        assert b.allow()
        b.record_failure()
        assert b.current_state() == "open"
        assert b.open_for_s == expected


def test_failure_rate_over_the_window_opens() -> None:
    clock = ManualClock()
    b = breaker(clock)
    for i in range(20):
        if i % 2:
            b.record_failure()
        else:
            b.record_success()
        if i < 9:
            assert b.current_state() == "closed"
    assert b.current_state() == "open"


def test_old_calls_leave_the_window() -> None:
    clock = ManualClock()
    b = breaker(clock)
    for _ in range(4):
        b.record_failure()
        b.record_success()
    b.record_failure()
    clock.advance(61)
    # Without trimming, this would be the tenth call with six failures.
    b.record_failure()
    assert b.current_state() == "closed"
    assert len(b.calls) == 1
    for _ in range(60):
        b.record_success()
    assert len(b.calls) == 50


def test_health_probes_open_and_close() -> None:
    clock = ManualClock()
    b = breaker(clock)
    b.record_probe(False)
    b.record_probe(False)
    assert b.current_state() == "closed"
    b.record_probe(True)
    for _ in range(3):
        b.record_probe(False)
    assert b.current_state() == "open"
    clock.advance(30)
    assert b.current_state() == "half_open"
    b.record_probe(True)
    assert b.current_state() == "closed"


def test_release_probe_frees_the_half_open_slot() -> None:
    clock = ManualClock()
    b = breaker(clock)
    for _ in range(5):
        b.record_failure()
    clock.advance(30)
    assert b.allow()
    assert not b.allow()
    b.release_probe()
    assert b.allow()
    assert b.gauge == 1


@pytest.mark.parametrize("failures", [0, 3])
def test_half_open_failure_reopens(failures: int) -> None:
    clock = ManualClock()
    b = breaker(clock)
    for _ in range(5 + failures):
        b.record_failure()
    clock.advance(30)
    assert b.allow()
    b.record_failure()
    assert b.current_state() == "open"
