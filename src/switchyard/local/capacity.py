"""Capacity control for a rented GPU, which decides when to start and stop it (design section 10.9).

Starting a rented GPU spends money, so this is off by default. In 'manual'
mode, which is the default, Switchyard only watches whether the backend is
up, routes around it when it is down through the health prober and the
breaker, and reports its idle cost through the accounting of design section
8.7. In 'script' mode the owner supplies `deploy/capacity/start.sh` and
`stop.sh` for an instance they already rent (H3) and turns capacity control
on, and the controller here runs those scripts. Claude Code never writes
such scripts, because they would create or change paid resources.

The rule keeps the instance on while the API spend it saves per hour beats
its hourly price plus a margin, and stops it once the saving has stayed
below that for `idle_minutes`. A start pays for the cold start, which is the
time the instance costs money before it can serve, so an instance that is
off starts only when the saving over the next hour, counted after the cold
start, beats the price of the whole hour. The saving is measured as what
the requests a backend served would have cost on a reference API model.
"""

from __future__ import annotations

import asyncio
import os
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Action = Literal["start", "stop", "hold"]
HOUR_S = 3600.0


@dataclass
class SavingsMeter:
    """API spend avoided over a sliding hour, from what each served request would have cost."""

    window_s: float = HOUR_S
    points: deque[tuple[float, float]] = field(default_factory=lambda: deque[tuple[float, float]]())

    def observe(self, now: float, avoided_usd: float) -> None:
        self.points.append((now, max(0.0, avoided_usd)))
        self._trim(now)

    def per_hour(self, now: float) -> float:
        self._trim(now)
        return sum(usd for _, usd in self.points) * HOUR_S / self.window_s

    def _trim(self, now: float) -> None:
        while self.points and now - self.points[0][0] > self.window_s:
            self.points.popleft()


@dataclass(frozen=True)
class CapacityRule:
    price_usd_per_hour: float
    margin_usd_per_hour: float = 0.10
    cold_start_s: float = 0.0
    horizon_s: float = HOUR_S

    def keeps_on(self, saved_usd_per_hour: float) -> bool:
        return saved_usd_per_hour > self.price_usd_per_hour + self.margin_usd_per_hour

    def start_pays(self, saved_usd_per_hour: float) -> bool:
        """Whether the saving after the cold start beats the price of the whole horizon."""
        useful_h = max(0.0, self.horizon_s - self.cold_start_s) / HOUR_S
        paid_h = self.horizon_s / HOUR_S
        return (
            saved_usd_per_hour * useful_h
            > (self.price_usd_per_hour + self.margin_usd_per_hour) * paid_h
        )


@dataclass
class CapacityController:
    rule: CapacityRule
    idle_minutes: float = 20.0
    below_since: float | None = None

    def decide(self, now: float, saved_usd_per_hour: float, up: bool) -> Action:
        if not up:
            self.below_since = None
            return "start" if self.rule.start_pays(saved_usd_per_hour) else "hold"
        if self.rule.keeps_on(saved_usd_per_hour):
            self.below_since = None
            return "hold"
        if self.below_since is None:
            self.below_since = now
        if now - self.below_since >= self.idle_minutes * 60.0:
            self.below_since = None
            return "stop"
        return "hold"


@dataclass(frozen=True)
class ScriptCapacity:
    """The owner's start and stop scripts, run only when they exist and are executable."""

    start_script: Path
    stop_script: Path
    timeout_s: float = 900.0

    def missing(self) -> list[str]:
        return [str(p) for p in (self.start_script, self.stop_script) if not os.access(p, os.X_OK)]

    async def run(self, action: Literal["start", "stop"]) -> int:
        script = self.start_script if action == "start" else self.stop_script
        if not os.access(script, os.X_OK):
            raise FileNotFoundError(f"{script} is missing or not executable")
        proc = await asyncio.create_subprocess_exec(
            str(script), stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
        )
        try:
            return await asyncio.wait_for(proc.wait(), timeout=self.timeout_s)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            raise
