"""Rate limiting, both for the providers we call and for the clients that call us (design section 12.4).

Upstream, each provider and model gets token buckets for requests and tokens
per minute, sized from config and shrunk by the provider's own headers, so
the gateway backs off before the provider starts refusing. A bucket that
cannot admit a request within its time budget makes that model infeasible
instead of queueing silently. For clients, each key and app gets requests per
minute, tokens per minute and a cap on concurrent requests, answered with 429
and `Retry-After` when exceeded.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime

from switchyard.core.clock import Clock

# One table per provider family, so a renamed header is a one-line fix.
REMAINING_HEADERS: dict[str, tuple[str, str]] = {
    "openai": ("x-ratelimit-remaining-requests", "x-ratelimit-remaining-tokens"),
    "anthropic": ("anthropic-ratelimit-requests-remaining", "anthropic-ratelimit-tokens-remaining"),
}
RESET_HEADERS: dict[str, tuple[str, str]] = {
    "openai": ("x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"),
    "anthropic": ("anthropic-ratelimit-requests-reset", "anthropic-ratelimit-tokens-reset"),
}


@dataclass
class TokenBucket:
    """A bucket that refills continuously at `capacity` per `period_s` seconds."""

    clock: Clock
    capacity: float
    period_s: float = 60.0
    tokens: float = -1.0
    updated: float = field(default=0.0)

    def __post_init__(self) -> None:
        if self.tokens < 0:
            self.tokens = self.capacity
        self.updated = self.clock.monotonic()

    def _refill(self) -> None:
        now = self.clock.monotonic()
        rate = self.capacity / self.period_s
        self.tokens = min(self.capacity, self.tokens + (now - self.updated) * rate)
        self.updated = now

    def wait_s(self, amount: float) -> float:
        """Seconds until `amount` tokens are available, which is infinite if it exceeds capacity."""
        self._refill()
        if amount > self.capacity:
            return math.inf
        missing = amount - self.tokens
        return 0.0 if missing <= 0 else missing / (self.capacity / self.period_s)

    def take(self, amount: float) -> None:
        self._refill()
        self.tokens -= amount

    def give_back(self, amount: float) -> None:
        self._refill()
        self.tokens = min(self.capacity, self.tokens + amount)

    def clamp(self, remaining: float) -> None:
        """Shrink to what the provider says is left, never growing past our own view."""
        self._refill()
        self.tokens = min(self.tokens, remaining)


def _parse_duration(value: str, now: datetime | None) -> float | None:
    """Read `1.5s`, `2m30s`, `150ms` or an RFC 3339 time into seconds from now."""
    text = value.strip()
    if not text:
        return None
    if text[0].isdigit() and ("T" not in text):
        total, number = 0.0, ""
        i = 0
        while i < len(text):
            ch = text[i]
            if ch.isdigit() or ch == ".":
                number += ch
                i += 1
                continue
            unit = "ms" if text.startswith("ms", i) else ch
            i += len(unit)
            scale = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}.get(unit)
            if scale is None or not number:
                return None
            total += float(number) * scale
            number = ""
        if number:
            total += float(number)
        return total
    if now is None:
        return None
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return max(0.0, (moment - now).total_seconds())


@dataclass
class UpstreamLimiter:
    """Requests-per-minute and tokens-per-minute buckets for one provider and model."""

    clock: Clock
    rpm: int | None = None
    tpm: int | None = None
    family: str = "openai"
    blocked_until: float = 0.0
    requests: TokenBucket | None = None
    tokens: TokenBucket | None = None

    def __post_init__(self) -> None:
        if self.rpm:
            self.requests = TokenBucket(self.clock, float(self.rpm))
        if self.tpm:
            self.tokens = TokenBucket(self.clock, float(self.tpm))

    def wait_s(self, tokens: int) -> float:
        wait = max(0.0, self.blocked_until - self.clock.monotonic())
        if self.requests is not None:
            wait = max(wait, self.requests.wait_s(1))
        if self.tokens is not None:
            wait = max(wait, self.tokens.wait_s(tokens))
        return wait

    def admit(self, tokens: int, within_s: float) -> bool:
        """Take capacity for one request if it is there within `within_s`, else leave it alone."""
        if self.wait_s(tokens) > within_s:
            return False
        if self.requests is not None:
            self.requests.take(1)
        if self.tokens is not None:
            self.tokens.take(tokens)
        return True

    def observe(self, headers: Mapping[str, str], now: datetime | None = None) -> dict[str, float]:
        """Shrink the buckets to the provider's remaining counts and honor a `Retry-After`."""
        seen: dict[str, float] = {}
        names = REMAINING_HEADERS.get(self.family)
        lower = {k.lower(): v for k, v in headers.items()}
        if names:
            for kind, name in zip(("requests", "tokens"), names, strict=True):
                value = lower.get(name)
                if value is None:
                    continue
                try:
                    remaining = float(value)
                except ValueError:
                    continue
                seen[kind] = remaining
                bucket = self.requests if kind == "requests" else self.tokens
                if bucket is not None:
                    bucket.clamp(remaining)
                elif remaining <= 0:
                    reset_name = RESET_HEADERS[self.family][0 if kind == "requests" else 1]
                    reset = _parse_duration(lower.get(reset_name, ""), now)
                    if reset is not None:
                        self.blocked_until = max(self.blocked_until, self.clock.monotonic() + reset)
        retry_after = lower.get("retry-after")
        if retry_after is not None:
            with contextlib.suppress(ValueError):
                self.blocked_until = max(
                    self.blocked_until, self.clock.monotonic() + float(retry_after)
                )
        return seen


@dataclass
class ClientLimits:
    rpm: int | None = 120
    tpm: int | None = 400_000
    concurrent: int | None = 32


@dataclass
class ClientLimiter:
    """Per key and app limits, which answer 429 with a `Retry-After` when a client goes too fast."""

    clock: Clock
    buckets: dict[tuple[str, str], tuple[TokenBucket | None, TokenBucket | None]] = field(
        default_factory=lambda: dict[
            tuple[str, str], tuple[TokenBucket | None, TokenBucket | None]
        ]()
    )
    active: dict[tuple[str, str], int] = field(default_factory=lambda: dict[tuple[str, str], int]())

    def check(self, key: tuple[str, str], limits: ClientLimits, tokens: int) -> float | None:
        """Admit one request and return None, or return how many seconds the client should wait."""
        if limits.concurrent is not None and self.active.get(key, 0) >= limits.concurrent:
            return 1.0
        pair = self.buckets.get(key)
        if pair is None:
            pair = (
                TokenBucket(self.clock, float(limits.rpm)) if limits.rpm else None,
                TokenBucket(self.clock, float(limits.tpm)) if limits.tpm else None,
            )
            self.buckets[key] = pair
        requests, token_bucket = pair
        wait = 0.0
        if requests is not None:
            wait = max(wait, requests.wait_s(1))
        if token_bucket is not None:
            wait = max(wait, token_bucket.wait_s(min(tokens, token_bucket.capacity)))
        if wait > 0:
            return max(1.0, math.ceil(wait))
        if requests is not None:
            requests.take(1)
        if token_bucket is not None:
            token_bucket.take(min(tokens, token_bucket.capacity))
        self.active[key] = self.active.get(key, 0) + 1
        return None

    def release(self, key: tuple[str, str]) -> None:
        self.active[key] = max(0, self.active.get(key, 0) - 1)
