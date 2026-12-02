"""Simulated arrivals and request shapes (M13)."""

from __future__ import annotations

import itertools
import random
import sqlite3
from pathlib import Path

import pytest

from switchyard.sim.workload import (
    TaskShape,
    WorkloadConfig,
    arrivals,
    bursty_times,
    diurnal_times,
    poisson_times,
    requests,
)


def test_poisson_arrivals_average_their_rate() -> None:
    times = poisson_times(5.0, 2_000.0, random.Random(1))
    assert len(times) == pytest.approx(10_000, rel=0.03)
    assert times == sorted(times)
    assert all(0 < t < 2_000 for t in times)


def test_diurnal_arrivals_peak_at_their_hour() -> None:
    cfg = WorkloadConfig(process="diurnal", rate=1.0, amplitude=0.8, peak_hour=14.0)
    times = diurnal_times(cfg, 86_400.0, random.Random(2))
    assert len(times) == pytest.approx(86_400, rel=0.03)
    peak = sum(1 for t in times if 13 * 3600 <= t < 15 * 3600)
    trough = sum(1 for t in times if 1 * 3600 <= t < 3 * 3600)
    # The rate at 14:00 is 1.8 and at 02:00 is 0.2, nine times less.
    assert peak / trough == pytest.approx(9.0, rel=0.25)


def test_bursty_arrivals_switch_between_two_rates() -> None:
    cfg = WorkloadConfig(
        process="bursty", rate=10.0, quiet_rate=0.0, mean_busy_s=60.0, mean_quiet_s=60.0
    )
    times = bursty_times(cfg, 20_000.0, random.Random(3))
    assert len(times) == pytest.approx(100_000, rel=0.15)
    gaps = [b - a for a, b in itertools.pairwise(times)]
    assert max(gaps) > 30.0


def test_a_ledger_replays_at_its_own_pace(tmp_path: Path) -> None:
    db = tmp_path / "ledger.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE requests (received_at TEXT)")
        for stamp in ("2026-12-01T10:00:00Z", "2026-12-01T10:00:10Z", "2026-12-01T10:01:00Z"):
            conn.execute("INSERT INTO requests VALUES (?)", (stamp,))
    cfg = WorkloadConfig(process="replay", replay_db=str(db), replay_speed=2.0)
    assert arrivals(cfg, 3_600.0, random.Random(0)) == [0.0, 5.0, 30.0]
    with pytest.raises(ValueError):
        arrivals(WorkloadConfig(process="replay"), 10.0, random.Random(0))
    empty = tmp_path / "empty.db"
    with sqlite3.connect(empty) as conn:
        conn.execute("CREATE TABLE requests (received_at TEXT)")
    assert (
        arrivals(WorkloadConfig(process="replay", replay_db=str(empty)), 10.0, random.Random(0))
        == []
    )


def test_requests_follow_the_mix_and_the_seed() -> None:
    cfg = WorkloadConfig(
        rate=20.0,
        interactive_share=0.25,
        tasks={
            "extract": TaskShape(weight=3, input_tokens=900),
            "reason": TaskShape(weight=1, output_tokens=400),
        },
    )
    first = requests(cfg, 500.0, seed=4)
    assert first == requests(cfg, 500.0, seed=4)
    assert first != requests(cfg, 500.0, seed=5)
    tasks = [r.task for r in first]
    assert tasks.count("extract") / len(tasks) == pytest.approx(0.75, abs=0.03)
    assert sum(r.kind == "interactive" for r in first) / len(first) == pytest.approx(0.25, abs=0.03)
    extract_in = [r.input_tokens for r in first if r.task == "extract"]
    assert sum(extract_in) / len(extract_in) == pytest.approx(900, rel=0.05)
