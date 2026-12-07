"""Reservations under concurrency and after a crash (design section 11.2, acceptance checks of M12)."""

from __future__ import annotations

import asyncio
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from switchyard.governance.budgets import Budget, Scope
from switchyard.governance.reservations import BudgetBook, BudgetExceeded
from switchyard.governance.store import GovernanceStore

SCOPE = Scope(app="agents", key_id="k1")


def budgets(limit: int = 1_000) -> list[Budget]:
    return [
        Budget(
            id="global", scope="global", period="month", limit_nusd=limit * 10, count_synthetic=True
        ),
        Budget(id="app", scope="app:agents", period="day", limit_nusd=limit, count_synthetic=True),
        Budget(id="key", scope="key:k1", period="day", limit_nusd=limit * 2, count_synthetic=True),
    ]


def events(store: GovernanceStore, kind: str) -> list[tuple[str, str, int]]:
    rows = store.query(
        "SELECT budget_id, request_id, amount_nusd FROM budget_events WHERE kind = ? ORDER BY id",
        (kind,),
    )
    return [(r["budget_id"], r["request_id"], r["amount_nusd"]) for r in rows]


async def test_a_reservation_holds_every_budget_in_scope_or_none() -> None:
    store = GovernanceStore()
    book = BudgetBook(store, budgets())
    first = await book.reserve("r1#1", SCOPE, 600, synthetic=True)
    assert first.budgets == ("app", "global", "key")
    assert book.status("app")["reserved_nusd"] == 600
    with pytest.raises(BudgetExceeded) as info:
        await book.reserve("r2#1", SCOPE, 500, synthetic=True)
    assert info.value.budget.id == "app"
    assert info.value.available_nusd == 400
    # The refused call held nothing on the budgets it did fit.
    assert book.status("global")["reserved_nusd"] == 600
    assert len(events(store, "reserve")) == 3
    await book.settle(first, 250)
    status = book.status("app")
    assert (status["spent_nusd"], status["reserved_nusd"]) == (250, 0)
    await book.settle(first, 999)
    assert book.status("app")["spent_nusd"] == 250


async def test_nothing_is_held_for_free_calls_or_calls_outside_every_budget() -> None:
    book = BudgetBook(GovernanceStore(), budgets())
    free = await book.reserve("r#1", SCOPE, 0, synthetic=True)
    assert free.budgets == ()
    local = await book.reserve("r#2", SCOPE, 100, local=True, synthetic=True)
    assert local.budgets == ()
    real = await book.reserve("r#3", SCOPE, 100, synthetic=False)
    assert real.budgets == ("app", "global", "key")
    await book.settle(real, 100)
    cash_only = BudgetBook(
        GovernanceStore(), [Budget(id="cash", scope="global", period="day", limit_nusd=1)]
    )
    fake = await cash_only.reserve("r#4", SCOPE, 100, synthetic=True)
    assert fake.budgets == ()
    await cash_only.settle(fake, 100)
    assert cash_only.status("cash")["spent_nusd"] == 0


async def test_a_real_cost_above_the_reservation_is_an_overrun() -> None:
    store = GovernanceStore()
    book = BudgetBook(store, budgets())
    held = await book.reserve("r#1", SCOPE, 100, synthetic=True)
    await book.settle(held, 130)
    assert events(store, "overrun") == [
        ("app", "r#1", 30),
        ("global", "r#1", 30),
        ("key", "r#1", 30),
    ]
    assert book.status("app")["spent_nusd"] == 130


async def test_a_budget_removed_while_reserved_settles_quietly() -> None:
    book = BudgetBook(GovernanceStore(), budgets())
    held = await book.reserve("r#1", SCOPE, 100, synthetic=True)
    for budget_id in ("app", "global", "key"):
        book.remove(budget_id)
    await book.settle(held, 100)
    assert held.settled


@pytest.mark.parametrize("seed", range(100))
async def test_200_concurrent_requests_never_overspend_a_budget_that_fits_50(seed: int) -> None:
    rng = random.Random(seed)
    worst = 1_000
    book = BudgetBook(GovernanceStore(), budgets(limit=50 * worst))
    admitted = 0

    async def call(i: int) -> None:
        nonlocal admitted
        await asyncio.sleep(rng.random() / 1_000)
        try:
            held = await book.reserve(f"r{i}#1", SCOPE, worst, synthetic=True)
        except BudgetExceeded:
            return
        admitted += 1
        await asyncio.sleep(rng.random() / 500)
        await book.settle(held, rng.randint(0, worst))

    await asyncio.wait_for(asyncio.gather(*(call(i) for i in range(200))), timeout=30)
    status = book.status("app")
    assert status["reserved_nusd"] == 0
    assert status["spent_nusd"] <= 50 * worst
    assert admitted >= 50


async def test_after_a_crash_open_reservations_settle_at_their_reserved_amounts(
    tmp_path: Path,
) -> None:
    store = GovernanceStore(tmp_path / "g.db")
    book = BudgetBook(store, budgets())
    done = await book.reserve("r1#1", SCOPE, 100, synthetic=True)
    await book.settle(done, 40)
    await book.reserve("r2#1", SCOPE, 300, synthetic=True)
    await book.reserve("r3#1", SCOPE, 200, synthetic=True)
    store.close()
    # The process died with two calls in flight, so a new book settles them in full.
    again = BudgetBook(GovernanceStore(tmp_path / "g.db"), budgets())
    assert again.recover() == 6
    status = again.status("app")
    assert (status["spent_nusd"], status["reserved_nusd"]) == (40 + 300 + 200, 0)
    assert again.recover() == 0
    assert again.status("app")["spent_nusd"] == 540


async def test_a_call_that_another_gateway_settled_in_flight_counts_its_real_cost(
    tmp_path: Path,
) -> None:
    store = GovernanceStore(tmp_path / "g.db")
    running = BudgetBook(store, budgets())
    held = await running.reserve("r1#1", SCOPE, 300, synthetic=True)
    # A second gateway starts on the same file while the call is in flight, and
    # cannot tell it from a call that a crash left open, so it settles it in full.
    starting = BudgetBook(GovernanceStore(tmp_path / "g.db"), budgets())
    assert starting.recover() == 3
    assert starting.status("app")["spent_nusd"] == 300
    await running.settle(held, 40)
    assert running.status("app")["spent_nusd"] == 40
    later = BudgetBook(GovernanceStore(tmp_path / "g.db"), budgets())
    assert later.recover() == 0
    assert later.status("app")["spent_nusd"] == 40


async def test_a_new_period_starts_from_zero_and_old_spend_stays_in_the_old_one(
    tmp_path: Path,
) -> None:
    now = [datetime(2026, 12, 1, 20, 0, tzinfo=UTC)]
    store = GovernanceStore()
    book = BudgetBook(store, budgets(), clock=lambda: now[0])
    held = await book.reserve("r#1", SCOPE, 100, synthetic=True)
    await book.settle(held, 100)
    store.conn.execute(
        "INSERT INTO budget_events (budget_id, request_id, kind, amount_nusd, at) VALUES ('app', NULL, 'adjust', 7, ?)",
        (now[0].isoformat(timespec="microseconds"),),
    )
    now[0] += timedelta(days=1)
    assert book.status("app")["spent_nusd"] == 0
    assert book.status("global")["spent_nusd"] == 100
    fresh = BudgetBook(store, budgets(), clock=lambda: now[0] - timedelta(days=1))
    fresh.recover()
    assert fresh.status("app")["spent_nusd"] == 107


async def test_limits_set_through_the_admin_api_last_across_restarts(tmp_path: Path) -> None:
    store = GovernanceStore()
    book = BudgetBook(store, budgets())
    book.set_limit("app", 50, "key:admin")
    book.set_limit("app", 60, "key:admin")
    with pytest.raises(BudgetExceeded):
        await book.reserve("r#1", SCOPE, 61, synthetic=True)
    again = BudgetBook(store, budgets())
    again.recover(["app"])
    assert again.accounts["app"].budget.limit_nusd == 60
    held = await again.reserve("r#2", SCOPE, 60, synthetic=True)
    assert again.status("app")["hard_reached"]
    assert [b.id for b in again.exhausted(SCOPE, synthetic=True)] == ["app"]
    await again.settle(held, 0)
    assert again.exhausted(SCOPE, synthetic=True) == []


async def test_adding_a_budget_recovers_its_own_events() -> None:
    store = GovernanceStore()
    book = BudgetBook(store, [])
    lease = Budget(
        id="lease:L", scope="lease:L", period="lease", limit_nusd=500, count_synthetic=True
    )
    book.add(lease)
    held = await book.reserve("r#1", Scope(app="a", key_id="k", lease_id="L"), 200, synthetic=True)
    await book.settle(held, 150)
    other = BudgetBook(store, [])
    other.add(lease)
    assert other.status("lease:L")["spent_nusd"] == 150
