"""The event loop, the backend models and the policies of the simulator (M13)."""

from __future__ import annotations

import random

import pytest

from switchyard.local.latency_model import LocalLatencyModel
from switchyard.sim.simulator import Job, LocalSim, Loop, Scenario, Simulation, load_scenario
from switchyard.sim.workload import SimRequest, TaskShape, WorkloadConfig


def test_events_run_in_time_order_with_ties_in_scheduling_order() -> None:
    loop = Loop()
    seen: list[str] = []
    loop.at(2.0, lambda: seen.append("b"))
    loop.at(1.0, lambda: seen.append("a"))
    loop.at(2.0, lambda: seen.append("c"))
    loop.at(1.5, lambda: loop.at(1.75, lambda: seen.append("nested")))
    loop.run()
    assert seen == ["a", "nested", "b", "c"]
    assert loop.now == 2.0


def test_a_full_local_backend_queues_in_arrival_order() -> None:
    loop = Loop()
    model = LocalLatencyModel(
        ttft_base_ms=100.0,
        prefill_tps=1_000.0,
        tpot_ms=10.0,
        slowdown_per_seq=0.0,
        queue_step_ms=0.0,
        max_num_seqs=1,
        sigma=0.0,
    )
    local = LocalSim(loop, model, random.Random(0), horizon_s=10.0)
    firsts: dict[int, float] = {}
    dones: dict[int, float] = {}

    def job(i: int) -> Job:
        req = SimRequest(i, 0.0, "interactive", "extract", 400, 50)
        return Job(
            req,
            lambda j, t: firsts.__setitem__(j.req.id, t),
            lambda j, t: dones.__setitem__(j.req.id, t),
        )

    loop.at(0.0, lambda: local.submit(job(1)))
    loop.at(0.0, lambda: local.submit(job(2)))
    loop.run()
    # Each takes 0.1 s to start, 0.4 s of prefill and 50 tokens of 10 ms, so 1 s in all, one after the other.
    assert firsts[1] == pytest.approx(0.5)
    assert dones[1] == pytest.approx(1.0)
    assert firsts[2] == pytest.approx(1.5)
    assert dones[2] == pytest.approx(2.0)
    assert local.busy_slot_s == pytest.approx(2.0)


def small(**kw: object) -> Scenario:
    tasks = {"extract": TaskShape(weight=1, input_tokens=900, output_tokens=120)}
    base: dict[str, object] = {
        "duration_s": 600.0,
        "max_num_seqs": 4,
        "workload": WorkloadConfig(rate=8.0, interactive_share=1.0, tasks=tasks),
    }
    return Scenario.model_validate({**base, **kw})


def test_local_first_queues_while_the_router_spills_over() -> None:
    first = Simulation(small(policy="local_first")).run()
    routed = Simulation(small()).run()
    assert first["local_share"] == 1.0
    assert first["cost_usd"] == 0.0
    assert routed["local_share"] < 1.0
    assert routed["interactive_p95_ttft_ms"] < first["interactive_p95_ttft_ms"]
    assert routed["met_targets_share"] > first["met_targets_share"]
    assert 0.0 < routed["local_utilization"] <= 1.0
    assert routed["decide_ms_mean"] is not None


def test_a_congestion_price_spills_sooner() -> None:
    plain = Simulation(small()).run()
    priced = Simulation(small(congestion_pi0=0.001)).run()
    assert priced["local_share"] < plain["local_share"]
    assert priced["cost_usd"] > plain["cost_usd"]


def test_a_hedge_pays_for_the_api_call_it_starts() -> None:
    hedged = Simulation(small(policy="local_first", hedge_after_ms=300.0)).run()
    assert hedged["hedged_share"] > 0.0
    assert hedged["cost_usd"] > 0.0
    plain = Simulation(small(policy="local_first")).run()
    assert hedged["interactive_p95_ttft_ms"] < plain["interactive_p95_ttft_ms"]


def test_pacing_tracks_a_budget_over_a_short_run() -> None:
    scenario = Scenario(
        duration_s=6 * 3600.0,
        workload=WorkloadConfig(rate=0.6),
        budget_usd=20.0,
        pacing_interval_s=60.0,
    )
    out = Simulation(scenario).run()
    pacing = out["pacing"]
    assert abs(pacing["relative_error"]) < 0.10
    assert pacing["trajectory"][0]["lambda"] > 0


def test_scenarios_load_from_yaml_and_reject_unknown_models() -> None:
    from pathlib import Path

    scenario = load_scenario(Path("scenarios/e8.yaml"))
    assert scenario.max_num_seqs == 8
    with pytest.raises(ValueError, match="lacks"):
        Simulation(Scenario(api_model="fake/missing"))
