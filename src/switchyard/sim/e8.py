"""Experiment E8 in simulation, which asks how load should spill over from a local GPU (design section 15.3).

Mixed interactive and batch traffic arrives at half, one, one and a half and
two times what the local backend can serve, and four policies handle it.
'local_first' sends everything to the local model, 'utility' is the router
with no congestion price, 'utility_congestion' adds the congestion price of
design section 8.4, which charges a request for the delay it imposes on the
others in the GPU's queue, and 'hedging' sends an interactive request to the
API as well when the local model has not started answering within half a
second. Each point reports the interactive p95 time to the first token, the
share of requests that met their targets, the cost and how much the local
backend did. The live run of E8 needs a GPU (H3), and this one runs the real
router over modelled backends.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from switchyard.bench.plots import e8_plot
from switchyard.bench.publish import write_report
from switchyard.bench.runs import Run, environment
from switchyard.local.latency_model import from_fake_profile
from switchyard.providers.fake.profile import load_profile
from switchyard.sim.simulator import Scenario, Simulation

LOADS = (0.5, 1.0, 1.5, 2.0)
VARIANTS: dict[str, dict[str, Any]] = {
    "local_first": {"policy": "local_first"},
    "utility": {"policy": "utility"},
    "utility_congestion": {"policy": "utility", "congestion_pi0": 0.001},
    "hedging": {"policy": "utility", "hedge_after_ms": 500.0},
}


def local_capacity(scenario: Scenario) -> float:
    """Requests a second the local backend finishes when every slot is busy, for the mean task."""
    profile = load_profile(scenario.profile)
    model = from_fake_profile(profile.models[scenario.local_model])
    slots = scenario.max_num_seqs or model.max_num_seqs
    tasks = scenario.workload.tasks
    weight = sum(t.weight for t in tasks.values())
    mean_in = sum(t.weight * t.input_tokens for t in tasks.values()) / weight
    mean_out = sum(t.weight * t.output_tokens for t in tasks.values()) / weight
    service_ms = model.ttft_base_ms + mean_in / model.prefill_tps * 1000.0
    service_ms += mean_out * model.tpot_ms * (1.0 + model.slowdown_per_seq * (slots - 1))
    return slots / (service_ms / 1000.0)


def run_e8(
    base: Scenario,
    root: Path = Path("results"),
    loads: tuple[float, ...] = LOADS,
    variants: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    chosen = variants or VARIANTS
    capacity = local_capacity(base)
    run = Run(
        "e8",
        root=root,
        settings={"scenario": base.model_dump_json(), "loads": str(loads)},
        seeds={"traffic": base.seed},
    )
    rows: list[dict[str, Any]] = []
    for load in loads:
        workload = base.workload.model_copy(update={"rate": load * capacity})
        for name, change in chosen.items():
            scenario = base.model_copy(
                update={**change, "workload": workload, "name": f"{name}@{load:g}"}
            )
            out = Simulation(scenario).run()
            rows.append(
                {
                    "variant": name,
                    "load": load,
                    "requests": out["requests"],
                    "interactive_p95_ttft_ms": out["interactive_p95_ttft_ms"],
                    "batch_p95_e2e_ms": out["batch_p95_e2e_ms"],
                    "met_targets_share": out["met_targets_share"],
                    "cost_per_request_usd": out["cost_usd"] / out["requests"]
                    if out["requests"]
                    else 0.0,
                    "local_share": out["local_share"],
                    "local_utilization": out["local_utilization"],
                    "hedged_share": out["hedged_share"],
                }
            )
    target = base.interactive_ttft_ms
    top = max(loads)
    within = {
        r["variant"]: r["interactive_p95_ttft_ms"] is not None
        and r["interactive_p95_ttft_ms"] <= target
        for r in rows
        if r["load"] == top
    }
    run.notes.append(
        "A simulation with the real router and pacing controller over modelled backends, not a live run, which needs H3."
    )
    run.notes.append(
        f"The local backend serves about {capacity:.1f} requests a second at full batch, and each point runs {base.duration_s:g} simulated seconds."
    )
    missed = sorted(v for v, ok in within.items() if not ok)
    if missed:
        run.notes.append(
            f"At {top:g} times capacity the interactive p95 time to first token passes its {target:g} ms target under {', '.join(missed)}."
        )
    metrics = {
        "capacity_rps": capacity,
        "duration_s": base.duration_s,
        "target_ms": target,
        "rows": rows,
        "within_target_at_top_load": within,
    }
    e8_plot(metrics, run.folder / "spillover.png")
    summary = run.finish("simulated", metrics, environment_=environment())
    write_report(run.folder, summary)
    return summary
