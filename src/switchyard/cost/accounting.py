"""Accounting cost, allocation of fixed GPU cost, and reconciliation (design section 8.7).

A period's fixed GPU cost, which is rent or the purchase price spread over
the hardware's life plus energy, is split over the requests the GPU served
by their GPU-seconds, and the time it sat idle is reported as idle cost
rather than hidden inside per-request numbers. The split uses whole
nanodollars that add up exactly to the fixed cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from switchyard.cost.money import apportion, nusd_to_usd


@dataclass(frozen=True)
class Allocation:
    per_request_nusd: dict[str, int]
    idle_nusd: int

    @property
    def total_nusd(self) -> int:
        return sum(self.per_request_nusd.values()) + self.idle_nusd


def allocate_fixed_cost(
    fixed_nusd: int, gpu_seconds: dict[str, float], capacity_s: float
) -> Allocation:
    """Spread `fixed_nusd` over requests by their share of the period's GPU capacity."""
    if fixed_nusd < 0 or capacity_s <= 0:
        raise ValueError("fixed cost must be non-negative and capacity positive")
    used = sum(max(0.0, g) for g in gpu_seconds.values())
    idle_s = max(0.0, capacity_s - used)
    weights = {k: max(0.0, g) for k, g in gpu_seconds.items()}
    weights["__idle__"] = idle_s
    parts = apportion(fixed_nusd, weights)
    idle = parts.pop("__idle__")
    return Allocation(per_request_nusd=parts, idle_nusd=idle)


def fixed_cost_per_hour_usd(
    *, purchase_usd: float, lifetime_hours: float, mean_kw: float, usd_per_kwh: float
) -> float:
    """Amortized fixed cost per hour of an owned GPU (design section 22.1)."""
    if lifetime_hours <= 0:
        raise ValueError("lifetime must be positive")
    return purchase_usd / lifetime_hours + mean_kw * usd_per_kwh


def reconciliation_drift(ours_nusd: int, provider_usd: Decimal) -> float:
    """Relative difference between our totals and a provider's reported cost, which should stay under 2%."""
    theirs = Decimal(provider_usd)
    if theirs == 0:
        return 0.0 if ours_nusd == 0 else 1.0
    return float(abs(nusd_to_usd(ours_nusd) - theirs) / theirs)


def breakeven(
    *,
    fixed_per_hour_usd: float,
    gpu_s_per_request: float,
    api_cost_per_request_usd: float,
    hours_per_month: float,
) -> tuple[float, float]:
    """Utilization and monthly request volume at which local serving costs the same as the API (design section 8.7)."""
    if api_cost_per_request_usd <= 0 or gpu_s_per_request <= 0:
        raise ValueError("costs and GPU time must be positive")
    u_star = fixed_per_hour_usd * gpu_s_per_request / (3600.0 * api_cost_per_request_usd)
    n_star = 3600.0 * u_star * hours_per_month / gpu_s_per_request
    return u_star, n_star
