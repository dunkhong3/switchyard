"""Prompt-cache plans, which decide when writing a provider's prompt cache pays (design section 9.4).

Writing a cache entry costs a premium over plain input, and each later read
within the entry's lifetime saves part of the input price, so a write pays
only when the expected reuses n within that lifetime satisfy
n (1 - r_read) > r_write - 1. With Anthropic's multipliers of 0.1 for a
read, 1.25 for a five-minute write and 2 for an hour, that is more than
0.28 reuses for five minutes and more than 1.11 for an hour. OpenAI caches
on its own, and its `prompt_cache_key` groups requests that share a
prefix, spread over several keys for a family that sends more than about
15 requests a minute.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

OPENAI_RPM_PER_KEY = 15
TTL_MINUTES = {"5m": 5.0, "1h": 60.0, "30m": 30.0, "12h": 720.0, "24h": 1440.0}


def reuse_threshold(read_multiplier: float, write_multiplier: float) -> float:
    """The expected reuses above which a write pays for itself."""
    if read_multiplier >= 1.0:
        return math.inf
    return (write_multiplier - 1.0) / (1.0 - read_multiplier)


def write_pays(expected_reuses: float, read_multiplier: float, write_multiplier: float) -> bool:
    return expected_reuses * (1.0 - read_multiplier) > write_multiplier - 1.0


def expected_reuses(requests_per_minute: float, ttl: str) -> float:
    """Reuses within an entry's lifetime, from the session's own request rate."""
    return requests_per_minute * TTL_MINUTES.get(ttl, 5.0)


@dataclass(frozen=True)
class WriteChoice:
    ttl: str | None
    reuses: float


def choose_ttl(
    requests_per_minute: float, read_multiplier: float, writes: dict[str, float]
) -> WriteChoice:
    """The shortest lifetime that covers the session's usual gap between requests and pays for its write.

    Every read refreshes an entry's lifetime, so a lifetime longer than the
    gap only adds to the write premium, and one shorter than the gap lets the
    entry expire before the next request.
    """
    if requests_per_minute <= 0:
        return WriteChoice(None, 0.0)
    gap = 1.0 / requests_per_minute
    for ttl, mult in sorted(writes.items(), key=lambda kv: TTL_MINUTES.get(kv[0], 5.0)):
        n = expected_reuses(requests_per_minute, ttl)
        if TTL_MINUTES.get(ttl, 5.0) >= gap and write_pays(n, read_multiplier, mult):
            return WriteChoice(ttl, n)
    return WriteChoice(None, 0.0)


def openai_cache_key(app: str, group: str, seq: int, requests_per_minute: float) -> str:
    """A key per (app, session or prompt family), spread over k keys when the group is busy."""
    k = max(1, math.ceil(requests_per_minute / OPENAI_RPM_PER_KEY))
    shard = f":{seq % k}" if k > 1 else ""
    digest = hashlib.sha256(f"{app}\x00{group}".encode()).hexdigest()[:24]
    return f"sy-{digest}{shard}"
