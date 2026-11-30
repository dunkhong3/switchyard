"""Retries with full-jitter backoff and a retry budget per backend (design section 12.2).

A retry waits a random time between zero and the smaller of five seconds and
200 ms doubled per attempt, which spreads retries out instead of letting them
arrive together. The budget is a token bucket per backend that every request
tops up by a tenth of a token and every retry drains by one, so retries stay
near ten percent of traffic and cannot snowball into a retry storm.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


def backoff_s(
    attempt: int, rng: random.Random, *, base_ms: float = 200.0, cap_ms: float = 5000.0
) -> float:
    """Full-jitter delay before retry number `attempt`, counting from zero."""
    ceiling = min(cap_ms, base_ms * (2**attempt))
    return rng.uniform(0.0, ceiling) / 1000.0


@dataclass
class RetryBudget:
    ratio: float = 0.10
    capacity: float = 10.0
    tokens: float = 10.0

    def on_request(self) -> None:
        self.tokens = min(self.capacity, self.tokens + self.ratio)

    def try_spend(self) -> bool:
        # Tenths add up with rounding error, so a hair under one still counts as one.
        if self.tokens >= 1.0 - 1e-9:
            self.tokens -= 1.0
            return True
        return False


def retry_delay(
    attempt: int,
    rng: random.Random,
    *,
    retry_after_s: float | None,
    remaining_s: float,
    base_ms: float = 200.0,
    cap_ms: float = 5000.0,
) -> float | None:
    """How long to wait before the next try, or None when it would not fit the deadline.

    A provider's `Retry-After` wins when it fits the time left, because the
    provider knows best when it will take traffic again.
    """
    delay = (
        retry_after_s
        if retry_after_s is not None
        else backoff_s(attempt, rng, base_ms=base_ms, cap_ms=cap_ms)
    )
    return delay if delay < remaining_s else None
