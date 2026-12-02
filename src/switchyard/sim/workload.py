"""Simulated traffic, which is arrival times plus the shape of each request (design section 19, M13).

Arrivals come from a Poisson process at a set rate, a bursty process that
switches between a busy and a quiet rate after exponentially long spells, a
diurnal process whose rate follows a day-long cosine, which is drawn by
thinning, a method that keeps each candidate arrival of a faster Poisson
process with the probability that the real rate allows, or a replay of the
arrival times in a ledger. Each request gets a task from the mix, token
counts drawn around that task's means, and a kind, which is interactive,
with a target on its time to the first token, or batch, with a target on
its whole duration. The same seed gives the same traffic.
"""

from __future__ import annotations

import math
import random
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Kind = Literal["interactive", "batch"]
DAY_S = 86_400.0


class TaskShape(BaseModel):
    model_config = ConfigDict(extra="forbid")

    weight: float = Field(default=1.0, gt=0.0)
    input_tokens: float = Field(default=600.0, gt=0.0)
    output_tokens: float = Field(default=150.0, gt=0.0)


class WorkloadConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    process: Literal["poisson", "bursty", "diurnal", "replay"] = "poisson"
    rate: float = Field(default=1.0, gt=0.0)
    quiet_rate: float = Field(default=0.2, ge=0.0)
    mean_busy_s: float = Field(default=120.0, gt=0.0)
    mean_quiet_s: float = Field(default=300.0, gt=0.0)
    amplitude: float = Field(default=0.6, ge=0.0, le=1.0)
    peak_hour: float = 14.0
    replay_db: str | None = None
    replay_speed: float = Field(default=1.0, gt=0.0)
    interactive_share: float = Field(default=0.5, ge=0.0, le=1.0)
    token_sigma: float = Field(default=0.5, ge=0.0)
    tasks: dict[str, TaskShape] = Field(
        default_factory=lambda: {
            "extract": TaskShape(weight=3, input_tokens=900, output_tokens=120),
            "classify": TaskShape(weight=3, input_tokens=300, output_tokens=20),
            "chat": TaskShape(weight=2, input_tokens=500, output_tokens=250),
            "reason": TaskShape(weight=1, input_tokens=400, output_tokens=400),
            "code": TaskShape(weight=1, input_tokens=700, output_tokens=350),
        }
    )


@dataclass(frozen=True)
class SimRequest:
    id: int
    t: float
    kind: Kind
    task: str
    input_tokens: int
    output_tokens: int


def poisson_times(
    rate: float, duration_s: float, rng: random.Random, start: float = 0.0
) -> list[float]:
    times: list[float] = []
    t = start
    while True:
        t += rng.expovariate(rate)
        if t >= start + duration_s:
            return times
        times.append(t)


def diurnal_times(cfg: WorkloadConfig, duration_s: float, rng: random.Random) -> list[float]:
    """Thinning: draw at the peak rate and keep each arrival with the share the cosine allows then."""
    peak = cfg.rate * (1.0 + cfg.amplitude)
    phase = cfg.peak_hour * 3600.0
    return [
        t
        for t in poisson_times(peak, duration_s, rng)
        if rng.random() * peak
        <= cfg.rate * (1.0 + cfg.amplitude * math.cos(2 * math.pi * (t - phase) / DAY_S))
    ]


def bursty_times(cfg: WorkloadConfig, duration_s: float, rng: random.Random) -> list[float]:
    times: list[float] = []
    t, busy = 0.0, True
    while t < duration_s:
        spell = min(
            rng.expovariate(1.0 / (cfg.mean_busy_s if busy else cfg.mean_quiet_s)), duration_s - t
        )
        rate = cfg.rate if busy else cfg.quiet_rate
        if rate > 0:
            times += poisson_times(rate, spell, rng, start=t)
        t += spell
        busy = not busy
    return times


def replay_times(path: Path, speed: float, duration_s: float) -> list[float]:
    """Arrival offsets of the requests in a ledger, sped up or slowed down by `speed`."""
    with sqlite3.connect(path) as conn:
        rows = conn.execute("SELECT received_at FROM requests ORDER BY received_at").fetchall()
    stamps = [datetime.fromisoformat(str(r[0]).replace("Z", "+00:00")).timestamp() for r in rows]
    if not stamps:
        return []
    return [o for o in ((s - stamps[0]) / speed for s in stamps) if o < duration_s]


def arrivals(cfg: WorkloadConfig, duration_s: float, rng: random.Random) -> list[float]:
    if cfg.process == "poisson":
        return poisson_times(cfg.rate, duration_s, rng)
    if cfg.process == "diurnal":
        return diurnal_times(cfg, duration_s, rng)
    if cfg.process == "bursty":
        return bursty_times(cfg, duration_s, rng)
    if cfg.replay_db is None:
        raise ValueError("a replay needs replay_db, the ledger to read arrivals from")
    return replay_times(Path(cfg.replay_db), cfg.replay_speed, duration_s)


def requests(cfg: WorkloadConfig, duration_s: float, seed: int) -> list[SimRequest]:
    rng = random.Random(seed)
    names = sorted(cfg.tasks)
    weights = [cfg.tasks[n].weight for n in names]
    sigma = cfg.token_sigma

    def draw(mean: float) -> int:
        # A log-normal draw whose mean is the task's mean.
        return max(1, round(mean * math.exp(rng.gauss(-sigma * sigma / 2, sigma))))

    out: list[SimRequest] = []
    for i, t in enumerate(arrivals(cfg, duration_s, rng)):
        task = rng.choices(names, weights)[0]
        shape = cfg.tasks[task]
        kind: Kind = "interactive" if rng.random() < cfg.interactive_share else "batch"
        out.append(
            SimRequest(i, t, kind, task, draw(shape.input_tokens), draw(shape.output_tokens))
        )
    return out
