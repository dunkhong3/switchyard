"""Injected clocks and deadlines, so that no logic reads the system time directly.

Every component that needs the time takes a `Clock`, which production code
fills with `SystemClock` and tests fill with `ManualClock`, so that backoff,
breaker windows and budget periods can be tested without waiting.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Protocol


class Clock(Protocol):
    """The time source every component receives, wall time and monotonic time apart."""

    def now(self) -> datetime:
        """Return the current wall time as an aware UTC datetime."""
        ...

    def monotonic(self) -> float:
        """Return seconds on a clock that never goes backwards, for durations."""
        ...

    async def sleep(self, seconds: float) -> None:
        """Wait for the given number of seconds on this clock."""
        ...


class SystemClock:
    """The real clock, which production code uses."""

    def now(self) -> datetime:
        return datetime.now(UTC)

    def monotonic(self) -> float:
        return time.monotonic()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(max(0.0, seconds))


_Waiter = tuple[float, asyncio.Future[None]]


def _empty_sleeps() -> list[float]:
    return []


def _empty_waiters() -> list[_Waiter]:
    return []


@dataclass
class ManualClock:
    """A clock that only moves when a test moves it.

    With `auto_advance` on, which is the default, `sleep` moves the clock
    forward at once and records the duration, so retry and backoff code runs
    instantly while a test can still check every delay it asked for. With it
    off, sleepers wait until a test calls `advance` far enough.
    """

    wall: datetime = field(default_factory=lambda: datetime(2026, 1, 1, tzinfo=UTC))
    mono: float = 1000.0
    auto_advance: bool = True
    sleeps: list[float] = field(default_factory=lambda: _empty_sleeps())
    _waiters: list[_Waiter] = field(default_factory=lambda: _empty_waiters())

    def now(self) -> datetime:
        return self.wall

    def monotonic(self) -> float:
        return self.mono

    def advance(self, seconds: float) -> None:
        """Move both clocks forward and wake every sleeper whose time has come."""
        self.mono += seconds
        self.wall += timedelta(seconds=seconds)
        due = [w for w in self._waiters if w[0] <= self.mono]
        self._waiters = [w for w in self._waiters if w[0] > self.mono]
        for _, fut in due:
            if not fut.done():
                fut.set_result(None)

    def set_wall(self, wall: datetime) -> None:
        """Jump the wall clock without moving monotonic time, as an NTP step would."""
        self.wall = wall

    async def sleep(self, seconds: float) -> None:
        seconds = max(0.0, seconds)
        self.sleeps.append(seconds)
        if self.auto_advance:
            self.advance(seconds)
            await asyncio.sleep(0)
            return
        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._waiters.append((self.mono + seconds, fut))
        await fut


@dataclass(frozen=True, slots=True)
class Deadline:
    """An absolute point on a clock's monotonic scale that a whole request must finish by."""

    expires_at: float
    clock: Clock

    @classmethod
    def after(cls, clock: Clock, seconds: float) -> Deadline:
        return cls(clock.monotonic() + seconds, clock)

    def remaining(self) -> float:
        return max(0.0, self.expires_at - self.clock.monotonic())

    def expired(self) -> bool:
        return self.remaining() <= 0.0

    def cap(self, seconds: float) -> float:
        """Return the smaller of a timeout and the time this deadline has left."""
        return min(seconds, self.remaining())

    def tightened(self, seconds: float) -> Deadline:
        """Return a deadline no later than this one and no later than `seconds` from now."""
        return Deadline(min(self.expires_at, self.clock.monotonic() + seconds), self.clock)


def utc_iso(moment: datetime) -> str:
    """Format a datetime as UTC ISO-8601 with a trailing Z and millisecond precision."""
    moment = moment.astimezone(UTC)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


def parse_utc_iso(text: str) -> datetime:
    """Parse the format `utc_iso` writes, and any ISO-8601 time with an offset."""
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(UTC)
