"""Experiment E9, which asks when serving a model ourselves beats paying a hosted API for it (design section 15.3).

A local GPU costs a fixed amount per hour, its rent or its purchase spread
over its life plus idle power, and a little more per request for the extra
energy, while a hosted API charges per token. At utilization u, which is the
share of the GPU's capacity within the latency targets that traffic uses,
a request costs F / (u R 3600) + e locally, where F is the hourly cost, R the
highest request rate that still meets the targets, which E2 measures, and e
the marginal energy cost of one request. The break-even utilization u* is
where that equals the hosted price C, so u* = F / ((C - e) R 3600), and
self-hosting never pays when C is at most e. The monthly volume at u* is
u* R 3600 730, since a month has about 730 hours. A cached prompt costs less
on the hosted side, so the hosted price is worked out at each cache hit rate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from switchyard.bench.loadgen import WORKLOADS
from switchyard.bench.plots import e9_plot
from switchyard.bench.publish import write_report
from switchyard.bench.runs import Run, environment

HOURS_PER_MONTH = 730.0


@dataclass(frozen=True)
class Hosted:
    input_per_mtok: float
    output_per_mtok: float
    cache_read_multiplier: float = 0.1

    def per_request(self, input_tokens: int, output_tokens: int, hit_rate: float = 0.0) -> float:
        cached = input_tokens * hit_rate
        fresh = input_tokens - cached
        return (
            fresh + cached * self.cache_read_multiplier
        ) * self.input_per_mtok / 1e6 + output_tokens * self.output_per_mtok / 1e6


def local_per_request(
    fixed_usd_per_hour: float, max_rate: float, utilization: float, energy_usd: float
) -> float:
    return fixed_usd_per_hour / (utilization * max_rate * 3600.0) + energy_usd


def break_even(
    fixed_usd_per_hour: float, max_rate: float, hosted_usd: float, energy_usd: float = 0.0
) -> float | None:
    """The utilization at which local and hosted cost the same per request, or None if hosted is always cheaper."""
    if hosted_usd <= energy_usd or max_rate <= 0:
        return None
    return fixed_usd_per_hour / ((hosted_usd - energy_usd) * max_rate * 3600.0)


def analyse(
    *,
    fixed_usd_per_hour: float,
    max_rate: float,
    input_tokens: int,
    output_tokens: int,
    hosted: Hosted,
    energy_usd: float = 0.0,
    hit_rates: tuple[float, ...] = (0.0, 0.5, 0.9),
    price_factors: tuple[float, ...] = (0.5, 1.0, 2.0),
) -> dict[str, Any]:
    cost = hosted.per_request(input_tokens, output_tokens)
    u = break_even(fixed_usd_per_hour, max_rate, cost, energy_usd)
    curve = [
        {
            "utilization": x / 20,
            "local_usd": local_per_request(fixed_usd_per_hour, max_rate, x / 20, energy_usd),
            "hosted_usd": cost,
        }
        for x in range(1, 21)
    ]
    sensitivity = [
        {
            "gpu_price_factor": f,
            "hit_rate": h,
            "break_even_utilization": break_even(
                fixed_usd_per_hour * f,
                max_rate,
                hosted.per_request(input_tokens, output_tokens, h),
                energy_usd,
            ),
        }
        for f in price_factors
        for h in hit_rates
    ]
    return {
        "hosted_usd_per_request": cost,
        "break_even_utilization": u,
        "monthly_requests": None if u is None or u > 1 else u * max_rate * 3600.0 * HOURS_PER_MONTH,
        "curve": curve,
        "sensitivity": sensitivity,
    }


@dataclass
class BreakEvenSettings:
    e2_summary: str
    fixed_usd_per_hour: float
    hosted: Hosted
    hosted_model: str
    energy_usd_per_request: float = 0.0


def run_e9(settings: BreakEvenSettings, root: Path = Path("results")) -> dict[str, Any]:
    """Break-even points for each workload of an E2 run, a dry run when E2 itself was one."""
    e2: dict[str, Any] = json.loads(Path(settings.e2_summary).read_text())
    run = Run(
        "e9",
        root=root,
        settings={
            "e2_run": e2["run_id"],
            "hosted_model": settings.hosted_model,
            "fixed_usd_per_hour": str(settings.fixed_usd_per_hour),
        },
    )
    workloads: dict[str, Any] = {}
    for name, rate in (e2["metrics"].get("highest_rate_within_targets") or {}).items():
        if rate is None:
            workloads[name] = None
            continue
        w = WORKLOADS[name]
        workloads[name] = analyse(
            fixed_usd_per_hour=settings.fixed_usd_per_hour,
            max_rate=float(rate),
            input_tokens=w.input_tokens,
            output_tokens=w.output_tokens,
            hosted=settings.hosted,
            energy_usd=settings.energy_usd_per_request,
        )
    status = "measured" if e2["status"] == "measured" else "dry_run"
    if status == "dry_run":
        run.notes.append(
            f"E2 run {e2['run_id']} was a dry run, so these break-even points come from the fake server and measure nothing."
        )
    first = next((v for v in workloads.values() if v is not None), None)
    if first is not None:
        e9_plot(first, run.folder / "break_even.png")
    summary = run.finish(
        status,
        {"e2_run": e2["run_id"], "hosted_model": settings.hosted_model, "workloads": workloads},
        environment_=environment(),
    )
    write_report(run.folder, summary)
    return summary
