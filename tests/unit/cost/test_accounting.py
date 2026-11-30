from __future__ import annotations

from decimal import Decimal

import pytest

from switchyard.cost.accounting import (
    allocate_fixed_cost,
    breakeven,
    fixed_cost_per_hour_usd,
    reconciliation_drift,
)


def test_fixed_cost_splits_by_gpu_seconds_with_idle_reported_apart() -> None:
    split = allocate_fixed_cost(1_000_000_000, {"a": 1.0, "b": 2.0}, capacity_s=4.0)
    assert split.per_request_nusd == {"a": 250_000_000, "b": 500_000_000}
    assert split.idle_nusd == 250_000_000
    assert split.total_nusd == 1_000_000_000


def test_split_adds_up_exactly_even_when_shares_do_not_divide() -> None:
    split = allocate_fixed_cost(10, {"a": 1.0, "b": 1.0, "c": 1.0}, capacity_s=3.0)
    assert split.per_request_nusd == {"a": 4, "b": 3, "c": 3}
    assert split.idle_nusd == 0
    over = allocate_fixed_cost(9, {"a": 5.0, "b": -1.0}, capacity_s=2.0)
    assert over.per_request_nusd == {"a": 9, "b": 0}
    assert over.idle_nusd == 0


def test_allocation_refuses_negative_cost_or_no_capacity() -> None:
    with pytest.raises(ValueError):
        allocate_fixed_cost(-1, {}, capacity_s=1.0)
    with pytest.raises(ValueError):
        allocate_fixed_cost(1, {}, capacity_s=0.0)


def test_owned_gpu_hourly_cost_is_amortization_plus_energy() -> None:
    assert fixed_cost_per_hour_usd(
        purchase_usd=20_000, lifetime_hours=20_000, mean_kw=0.5, usd_per_kwh=0.2
    ) == pytest.approx(1.1)
    with pytest.raises(ValueError):
        fixed_cost_per_hour_usd(purchase_usd=1, lifetime_hours=0, mean_kw=0, usd_per_kwh=0)


def test_reconciliation_drift_is_relative_to_the_provider() -> None:
    assert reconciliation_drift(1_020_000_000, Decimal("1.00")) == pytest.approx(0.02)
    assert reconciliation_drift(0, Decimal(0)) == 0.0
    assert reconciliation_drift(5, Decimal(0)) == 1.0


def test_breakeven_matches_its_closed_form() -> None:
    u_star, n_star = breakeven(
        fixed_per_hour_usd=1.1,
        gpu_s_per_request=0.5,
        api_cost_per_request_usd=0.001,
        hours_per_month=730,
    )
    assert u_star == pytest.approx(0.55 / 3.6)
    # The volume simplifies to fixed cost per hour x hours / API cost per request.
    assert n_star == pytest.approx(1.1 * 730 / 0.001)
    with pytest.raises(ValueError):
        breakeven(
            fixed_per_hour_usd=1, gpu_s_per_request=0, api_cost_per_request_usd=1, hours_per_month=1
        )
