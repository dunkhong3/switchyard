"""The acceptance checks of M13 at full size, which run nightly (design section 20.8)."""

from __future__ import annotations

from pathlib import Path

import pytest

from switchyard.sim.e8 import run_e8
from switchyard.sim.simulator import Simulation, load_scenario

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("name", ["pacing-day", "diurnal-day"])
def test_a_day_of_50000_requests_runs_in_a_minute_and_paces_to_its_budget(name: str) -> None:
    out = Simulation(load_scenario(Path(f"scenarios/{name}.yaml"))).run()
    assert out["requests"] >= 49_000
    assert out["wall_s"] < 60.0
    pacing = out["pacing"]
    assert abs(pacing["relative_error"]) <= 0.10
    # Steady over the last quarter of the day, which is what not oscillating means here.
    assert pacing["lambda_tail_cv"] < 0.30


def test_spillover_keeps_the_interactive_tail_within_target_at_twice_capacity(
    tmp_path: Path,
) -> None:
    base = load_scenario(Path("scenarios/e8.yaml"))
    summary = run_e8(base, tmp_path, loads=(2.0,))
    within = summary["metrics"]["within_target_at_top_load"]
    assert within["utility_congestion"]
    assert not within["local_first"]
