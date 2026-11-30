"""Circuit breakers, one per backend and model (design section 12.3).

A breaker watches the last 60 seconds or the last 50 calls. It opens at a
failure rate of 50% or more over at least 10 calls, after 5 failures in a
row, or after 3 failed health probes, and while open it turns calls away.
After 30 seconds, doubling on each repeated trip up to five minutes, it lets
one probe through in the half-open state, and a success closes it again.
Time comes from the injected clock, so tests can walk through every state.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Literal

from switchyard.core.clock import Clock

BreakerState = Literal["closed", "open", "half_open"]
STATE_GAUGE: dict[BreakerState, int] = {"closed": 0, "half_open": 1, "open": 2}


@dataclass
class BreakerSettings:
    window_s: float = 60.0
    window_calls: int = 50
    failure_rate: float = 0.5
    min_calls: int = 10
    consecutive: int = 5
    open_s: float = 30.0
    max_open_s: float = 300.0
    failed_probes: int = 3


@dataclass
class CircuitBreaker:
    clock: Clock
    settings: BreakerSettings = field(default_factory=BreakerSettings)
    state: BreakerState = "closed"
    opened_at: float = 0.0
    open_for_s: float = 0.0
    trips: int = 0
    consecutive_failures: int = 0
    failed_probes: int = 0
    probe_in_flight: bool = False
    calls: deque[tuple[float, bool]] = field(default_factory=lambda: deque[tuple[float, bool]]())

    def _trim(self) -> None:
        horizon = self.clock.monotonic() - self.settings.window_s
        while self.calls and (
            self.calls[0][0] < horizon or len(self.calls) > self.settings.window_calls
        ):
            self.calls.popleft()

    def current_state(self) -> BreakerState:
        if self.state == "open" and self.clock.monotonic() - self.opened_at >= self.open_for_s:
            self.state = "half_open"
            self.probe_in_flight = False
        return self.state

    def allow(self) -> bool:
        """Whether a call may go to this backend now, reserving the single half-open probe."""
        state = self.current_state()
        if state == "closed":
            return True
        if state == "half_open" and not self.probe_in_flight:
            self.probe_in_flight = True
            return True
        return False

    def _open(self) -> None:
        self.trips += 1
        self.open_for_s = min(
            self.settings.max_open_s, self.settings.open_s * (2 ** (self.trips - 1))
        )
        self.state = "open"
        self.opened_at = self.clock.monotonic()
        self.probe_in_flight = False

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.failed_probes = 0
        if self.current_state() == "half_open":
            self.state = "closed"
            self.trips = 0
            self.calls.clear()
        self.calls.append((self.clock.monotonic(), True))
        self._trim()

    def record_failure(self) -> None:
        state = self.current_state()
        self.consecutive_failures += 1
        self.calls.append((self.clock.monotonic(), False))
        self._trim()
        if state == "half_open":
            self._open()
            return
        if state == "open":
            return
        failures = sum(1 for _, ok in self.calls if not ok)
        rate_trip = (
            len(self.calls) >= self.settings.min_calls
            and failures / len(self.calls) >= self.settings.failure_rate
        )
        if rate_trip or self.consecutive_failures >= self.settings.consecutive:
            self._open()

    def release_probe(self) -> None:
        """Free a half-open probe whose call ended in a way that says nothing about health."""
        self.probe_in_flight = False

    def record_probe(self, ok: bool) -> None:
        """Feed a health-probe result, which can open the breaker or close a half-open one."""
        if ok:
            self.failed_probes = 0
            if self.current_state() == "half_open":
                self.record_success()
            return
        self.failed_probes += 1
        if self.failed_probes >= self.settings.failed_probes and self.current_state() != "open":
            self._open()

    @property
    def gauge(self) -> int:
        return STATE_GAUGE[self.current_state()]
