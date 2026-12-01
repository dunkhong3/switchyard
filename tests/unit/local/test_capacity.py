"""The capacity rule for a rented GPU (design section 10.9)."""

from __future__ import annotations

import asyncio
import stat
from pathlib import Path

import pytest

from switchyard.local.capacity import (
    CapacityController,
    CapacityRule,
    SavingsMeter,
    ScriptCapacity,
)


def test_an_instance_stays_on_while_it_saves_more_than_it_costs() -> None:
    rule = CapacityRule(price_usd_per_hour=1.20, margin_usd_per_hour=0.10)
    assert rule.keeps_on(1.31)
    assert not rule.keeps_on(1.30)


def test_a_cold_start_must_pay_for_itself_within_the_hour() -> None:
    # Fifteen minutes of cold start leave 45 useful minutes, so the saving
    # must beat 1.30 / 0.75 = 1.733 dollars an hour for a start to pay.
    rule = CapacityRule(price_usd_per_hour=1.20, margin_usd_per_hour=0.10, cold_start_s=900)
    assert not rule.start_pays(1.70)
    assert rule.start_pays(1.74)
    assert not CapacityRule(price_usd_per_hour=1.0, cold_start_s=3_600).start_pays(100.0)


def test_the_controller_stops_only_after_the_idle_minutes() -> None:
    controller = CapacityController(CapacityRule(price_usd_per_hour=1.0), idle_minutes=20)
    assert controller.decide(0.0, saved_usd_per_hour=5.0, up=True) == "hold"
    assert controller.decide(60.0, saved_usd_per_hour=0.5, up=True) == "hold"
    assert controller.decide(60.0 + 19 * 60, saved_usd_per_hour=0.5, up=True) == "hold"
    # A good minute in between resets the timer.
    assert controller.decide(60.0 + 19.5 * 60, saved_usd_per_hour=3.0, up=True) == "hold"
    assert controller.decide(1_500.0, saved_usd_per_hour=0.5, up=True) == "hold"
    assert controller.decide(1_500.0 + 20 * 60, saved_usd_per_hour=0.5, up=True) == "stop"
    assert controller.decide(4_000.0, saved_usd_per_hour=0.5, up=False) == "hold"
    assert controller.decide(4_060.0, saved_usd_per_hour=2.0, up=False) == "start"


def test_the_meter_counts_the_last_hour_only() -> None:
    meter = SavingsMeter()
    meter.observe(0.0, 0.50)
    meter.observe(1_800.0, 0.25)
    meter.observe(1_900.0, -1.0)
    assert meter.per_hour(1_900.0) == pytest.approx(0.75)
    assert meter.per_hour(3_700.0) == pytest.approx(0.25)
    assert SavingsMeter(window_s=1_800.0).per_hour(0.0) == 0.0


def _script(path: Path, body: str) -> Path:
    path.write_text("#!/bin/sh\n" + body + "\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_scripts_run_only_when_they_exist_and_are_executable(tmp_path: Path) -> None:
    start = _script(tmp_path / "start.sh", f"touch {tmp_path / 'started'}")
    stop = tmp_path / "stop.sh"
    scripts = ScriptCapacity(start, stop)
    assert scripts.missing() == [str(stop)]
    assert asyncio.run(scripts.run("start")) == 0
    assert (tmp_path / "started").exists()
    with pytest.raises(FileNotFoundError):
        asyncio.run(scripts.run("stop"))
    slow = ScriptCapacity(_script(tmp_path / "slow.sh", "sleep 5"), stop, timeout_s=0.2)
    with pytest.raises(TimeoutError):
        asyncio.run(slow.run("start"))
