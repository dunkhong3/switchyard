"""Gauges that describe the gateway's state rather than its traffic (design section 13.2).

Counters and histograms are fed where their events happen, but a gauge such as
a budget's spend ratio or a backend's queue depth describes state, so a
background task reads that state every `telemetry.metrics.refresh_s` seconds
and sets every gauge at once. Lease budgets are left out of the spend ratio,
because each lease is one run and its ID would make the number of time series
grow without bound. GPU power comes from NVML, which is NVIDIA's management
library, through `nvidia-ml-py` in the `gpu` extra, and a machine without it
reports no power series at all rather than a zero that looks like a reading.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

from switchyard.governance.pacing import curve_share, linear_share

if TYPE_CHECKING:
    from switchyard.execution.gateway import Gateway

# Residency as the gauge reports it, where 'not loaded' means the backend is
# unreachable or its breaker is open, so it cannot serve without a restart.
NOT_LOADED, ASLEEP, AWAKE = 0, 1, 2


def refresh(gw: Gateway) -> None:
    """Set every state gauge from the gateway's current state."""
    _governance(gw)
    _backends(gw)
    _gpu_power(gw)


def _governance(gw: Gateway) -> None:
    m, gov = gw.metrics, gw.governance
    now = gw.clock.now()
    for budget_id, account in list(gov.book.accounts.items()):
        status = gov.book.status(budget_id)
        if status["period"] == "lease":
            continue
        limit = float(status["limit_nusd"])  # type: ignore[arg-type]
        spent = float(status["spent_nusd"])  # type: ignore[arg-type]
        m.budget_spend_ratio.labels(budget_id).set(spent / limit if limit > 0 else 0.0)
        # The same F(t) the pacing controller steers by (design section 11.4).
        share = (
            curve_share(now, account.start, account.end, gov.traffic_curve)
            if gov.traffic_curve
            else linear_share(now, account.start, account.end)
        )
        m.budget_pace_ratio.labels(budget_id).set(share)
    for app in gw.config.apps:
        m.lambda_gauge.labels(app).set(gov.lambda_for(app))
    m.approvals_pending.set(gov.approvals.pending_count())


def _backends(gw: Gateway) -> None:
    m = gw.metrics
    for provider in gw.config.providers:
        if not provider.local or provider.id not in gw.adapters:
            continue
        models = [b.id for b in gw.config.models if b.provider == provider.id]
        waiting, kv = 0, 0.0
        for model in models:
            _, queued, usage, asleep = gw.backend_load(provider.id, model)
            waiting += queued
            kv = max(kv, usage)
            if gw.breaker(provider.id, model).gauge == 2:
                state = NOT_LOADED
            else:
                state = ASLEEP if asleep else AWAKE
            m.backend_residency.labels(provider.id, model).set(state)
        m.backend_queue_depth.labels(provider.id).set(waiting)
        m.backend_kv_cache_usage.labels(provider.id).set(kv)


def _gpu_power(gw: Gateway) -> None:
    for index, watts in gpu_power().items():
        gw.metrics.gpu_power_watts.labels(str(index)).set(watts)


def gpu_power() -> dict[int, float]:
    """Each GPU's power draw in watts from NVML, or nothing when NVML is missing or fails."""
    try:
        import pynvml  # type: ignore[import-not-found]  # in the `gpu` extra only
    except ImportError:
        return {}
    nvml: Any = pynvml
    out: dict[int, float] = {}
    with contextlib.suppress(Exception):  # no driver, or no GPU, means no reading
        nvml.nvmlInit()
        try:
            for i in range(int(nvml.nvmlDeviceGetCount())):
                handle = nvml.nvmlDeviceGetHandleByIndex(i)
                out[i] = float(nvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
        finally:
            nvml.nvmlShutdown()
    return out
