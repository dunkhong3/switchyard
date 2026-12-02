"""Budget periods, scopes and what counts (design section 11.1)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from switchyard.core.config import BudgetConfig
from switchyard.governance.budgets import FOREVER, Budget, Scope, applies, counts, period_bounds

LA = "America/Los_Angeles"


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def test_a_config_becomes_a_budget_in_nanodollars() -> None:
    budget = Budget.from_config(
        BudgetConfig(id="b", scope="global", limit_usd=12.5, soft_limit_pct=80)
    )
    assert budget.limit_nusd == 12_500_000_000
    assert budget.soft_limit_nusd == 10_000_000_000
    assert budget.on_hard == "local_only"
    assert not budget.count_synthetic


def test_a_day_starts_at_local_midnight() -> None:
    # 10:00 UTC on 1 December is 02:00 in Los Angeles, eight hours behind.
    start, end = period_bounds("day", LA, utc(2026, 12, 1, 10, 0))
    assert start == utc(2026, 12, 1, 8, 0)
    assert end == utc(2026, 12, 2, 8, 0)
    # 07:00 UTC is still 30 November there.
    assert period_bounds("day", LA, utc(2026, 12, 1, 7, 0))[0] == utc(2026, 11, 30, 8, 0)


def test_days_across_daylight_saving_changes_end_at_local_midnight() -> None:
    # Clocks went forward on 8 March 2026 and back on 1 November 2026 in Los Angeles.
    start, end = period_bounds("day", LA, utc(2026, 3, 8, 20, 0))
    assert end - start == timedelta(hours=23)
    start, end = period_bounds("day", LA, utc(2026, 11, 1, 20, 0))
    assert end - start == timedelta(hours=25)


def test_weeks_start_on_monday_and_months_on_the_first() -> None:
    # 2 December 2026 is a Wednesday, so its week began on Monday 30 November.
    start, end = period_bounds("week", "UTC", utc(2026, 12, 2, 12))
    assert (start, end) == (utc(2026, 11, 30), utc(2026, 12, 7))
    start, end = period_bounds("month", "UTC", utc(2026, 12, 31, 23))
    assert (start, end) == (utc(2026, 12, 1), utc(2027, 1, 1))
    start, end = period_bounds("month", "UTC", utc(2026, 2, 10))
    assert (start, end) == (utc(2026, 2, 1), utc(2026, 3, 1))
    assert period_bounds("lease", LA, utc(2026, 1, 1)) == FOREVER
    with pytest.raises(ValueError, match="fortnight"):
        period_bounds("fortnight", LA, utc(2026, 1, 1))


def test_scopes_pick_the_budgets_a_request_must_fit() -> None:
    def budget(scope: str, id: str = "b") -> Budget:
        return Budget(id=id, scope=scope, period="day", limit_nusd=1)

    scope = Scope(app="trading", key_id="k1", lease_id="L", key_budgets=("named",))
    assert applies(budget("global"), scope)
    assert applies(budget("app:trading"), scope)
    assert not applies(budget("app:eval"), scope)
    assert applies(budget("key:k1"), scope)
    assert not applies(budget("key:k2"), scope)
    assert applies(budget("lease:L"), scope)
    assert not applies(budget("lease:L"), Scope(app="trading", key_id="k1"))
    assert applies(budget("key:other", id="named"), scope)
    assert not applies(budget("team:x"), scope)


def test_only_cash_counts_unless_a_budget_asks_for_more() -> None:
    plain = Budget(id="b", scope="global", period="day", limit_nusd=1)
    assert counts(plain, local=False, synthetic=False)
    assert not counts(plain, local=True, synthetic=False)
    assert not counts(plain, local=False, synthetic=True)
    broad = Budget(
        id="b", scope="global", period="day", limit_nusd=1, count_local=True, count_synthetic=True
    )
    assert counts(broad, local=True, synthetic=True)
