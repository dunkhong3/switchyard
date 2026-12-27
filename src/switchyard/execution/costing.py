"""Putting a cost on each attempt and each request, in nanodollars (design sections 8.3, 8.4 and 8.7).

An API attempt's cost is its real usage priced by the catalog, and a fake
that plays a paid API is priced the same way from its synthetic catalog
price. A local attempt costs no cash, and until the measured throughput
curves of M11 exist its GPU time is its wall time divided by the requests
the backend was already serving, which is its share of the batch.
"""

from __future__ import annotations

from typing import Any

from switchyard.core.config import AppConfig
from switchyard.core.types import CanonicalRequest, Usage
from switchyard.cost.estimate import api_cost, energy_joules, estimate_api_cost_usd, usage_cost
from switchyard.cost.money import format_usd, nusd_to_usd
from switchyard.execution.gateway import Gateway
from switchyard.execution.plan import Target, output_limit
from switchyard.execution.records import AttemptRecord
from switchyard.execution.speeds import Answer


def estimate_nusd(gw: Gateway, req: CanonicalRequest, target: Target) -> int | None:
    """The decision cost before a call, with no cache hits and the catalog's typical output length."""
    entry = target.entry
    if target.local or not entry.price.priced:
        return None
    task = req.controls.task or "default"
    expected_output = entry.output_tokens_for(task)
    limit = req.params.max_output_tokens
    if limit is not None:
        expected_output = min(expected_output, limit)
    input_tokens = gw.tokens.estimate(target.model, req)
    usd = estimate_api_cost_usd(
        entry,
        input_tokens=input_tokens,
        expected_cached=0,
        planned_writes={},
        expected_output=expected_output,
    )
    return round(usd * 1e9)


def settle_attempt(
    gw: Gateway, target: Target, attempt: AttemptRecord, usage: Usage | None, backend_load: int
) -> None:
    """Fill an attempt's cost, savings, GPU time and energy from what it actually used, and note how
    long a hosted model took over it."""
    if usage is None:
        return
    provider = gw.config.provider(target.provider_id)
    if target.local:
        attempt.cost_nusd = 0
        attempt.cache_savings_nusd = 0
        if attempt.total_ms is not None:
            attempt.gpu_seconds = attempt.total_ms / 1000.0 / max(1, backend_load + 1)
            if provider is not None and provider.payment is not None:
                attempt.energy_j = energy_joules(attempt.gpu_seconds, provider.payment)
        meter = gw.savings.get(target.provider_id)
        reference = gw.config.local.capacity.reference_model
        entry = gw.catalog.get(reference) if reference else None
        if meter is not None and entry is not None:
            # What the reference API model would have charged is what this rented GPU saved.
            avoided = usage_cost(entry, usage).total_nusd
            meter.observe(gw.clock.monotonic(), float(nusd_to_usd(avoided)))
        return
    breakdown = usage_cost(target.entry, usage)
    attempt.cost_nusd = breakdown.total_nusd
    attempt.cache_savings_nusd = breakdown.savings_nusd
    if attempt.status == "ok" and attempt.total_ms is not None and not usage.estimated:
        gw.speeds.observe(
            target.provider_id,
            target.model,
            Answer(usage.output_tokens, attempt.total_ms, attempt.ttft_ms),
        )


def request_totals(attempts: list[AttemptRecord]) -> tuple[int | None, int | None, int | None]:
    """The request's estimated cost, real cost and cache savings, summed over its attempts."""
    costs = [a.cost_nusd for a in attempts if a.cost_nusd is not None]
    savings = [a.cache_savings_nusd for a in attempts if a.cache_savings_nusd is not None]
    estimate = next((a.est_cost_nusd for a in attempts if a.est_cost_nusd is not None), None)
    return estimate, (sum(costs) if costs else None), (sum(savings) if savings else None)


def usd_or_none(nusd: int | None) -> str | None:
    return None if nusd is None else format_usd(nusd)


def attempt_summary(attempt: AttemptRecord) -> dict[str, Any]:
    usage = attempt.usage
    return {
        "n": attempt.n,
        "backend_id": attempt.backend_id,
        "model": attempt.model,
        "status": attempt.status,
        "error_class": attempt.error_class,
        "ttft_ms": attempt.ttft_ms,
        "total_ms": attempt.total_ms,
        "usage": usage.model_dump() if usage else None,
        "cost_usd": usd_or_none(attempt.cost_nusd),
        "gpu_seconds": attempt.gpu_seconds,
        "transforms": list(attempt.transforms),
    }


def worst_case_nusd(
    gw: Gateway, req: CanonicalRequest, app: AppConfig, prompt_tokens: int, target: Target
) -> int:
    """An attempt's most expensive outcome, with every prompt token uncached and the full output limit,
    plus the premium of any cache write it plans (design section 11.2)."""
    entry = target.entry
    if target.local or not entry.price.priced:
        return 0
    plan = target.cache_plan
    # At worst the whole prompt is written to the cache the plan asks for.
    writes = (
        {plan.ttl: prompt_tokens} if plan is not None and plan.ttl and plan.breakpoints else None
    )
    return api_cost(
        entry,
        input_tokens=prompt_tokens,
        output_tokens=output_limit(req, app, entry),
        writes=writes,
    ).total_nusd
