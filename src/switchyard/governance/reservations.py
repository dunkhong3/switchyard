"""Reservations, which make a budget impossible to overspend under concurrency (design section 11.2, ADR 0005).

Before a call goes out it reserves its worst-case cost against every budget
in its scope. It takes each budget's lock in sorted order, so two requests
never wait on each other's locks and nothing can deadlock, checks that the
reservation fits every budget, and writes a `reserve` event for each in one
synchronous transaction, all before any lock is released. Afterwards the
call settles to its real cost, which replaces the reservation and gives the
rest back, and a real cost above the reservation, which only an estimate
that ran low can cause, is also written as an `overrun` event.

On startup the book reads the current period's events, and settles every
reservation that has no settlement at its reserved amount, which may count
too much after a crash but never too little. Each reservation counts once,
at its latest settlement, because a gateway that starts beside a running one
also settles the calls still in flight there, at their reserved amounts, and
the real costs that the running gateway settles afterwards take their place.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime

from switchyard.governance.budgets import Budget, Scope, applies, counts, period_bounds
from switchyard.governance.store import GovernanceStore


class BudgetExceeded(Exception):
    def __init__(self, budget: Budget, needed_nusd: int, available_nusd: int) -> None:
        super().__init__(
            f"budget {budget.id} has {available_nusd} nanodollars left, {needed_nusd} needed"
        )
        self.budget = budget
        self.needed_nusd = needed_nusd
        self.available_nusd = available_nusd


@dataclass
class Reservation:
    key: str
    budgets: tuple[str, ...]
    amount_nusd: int
    settled: bool = False


@dataclass
class _Account:
    budget: Budget
    start: datetime
    end: datetime
    spent_nusd: int = 0
    reserved_nusd: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def available_nusd(self) -> int:
        return self.budget.limit_nusd - self.spent_nusd - self.reserved_nusd


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="microseconds")


def _utc_now() -> datetime:
    return datetime.now(UTC)


class BudgetBook:
    def __init__(
        self,
        store: GovernanceStore,
        budgets: Iterable[Budget] = (),
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self.store = store
        self.clock = clock
        self.accounts: dict[str, _Account] = {}
        for budget in budgets:
            self.add(budget, recover=False)

    def add(self, budget: Budget, *, recover: bool = True) -> None:
        start, end = period_bounds(budget.period, budget.timezone, self.clock())
        self.accounts[budget.id] = _Account(budget, start, end)
        if recover:
            self.recover([budget.id])

    def remove(self, budget_id: str) -> None:
        self.accounts.pop(budget_id, None)

    def set_limit(self, budget_id: str, limit_nusd: int, actor: str) -> None:
        account = self.accounts[budget_id]
        account.budget = replace(account.budget, limit_nusd=limit_nusd)
        with self.store.transaction() as conn:
            conn.execute(
                "INSERT INTO budgets (id, limit_nusd, updated_at, updated_by) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET limit_nusd = excluded.limit_nusd, "
                "updated_at = excluded.updated_at, updated_by = excluded.updated_by",
                (budget_id, limit_nusd, _iso(self.clock()), actor),
            )

    def _roll(self, account: _Account, now: datetime) -> None:
        """Start a new period once the old one ends, carrying only reservations still open."""
        if now < account.end:
            return
        account.start, account.end = period_bounds(
            account.budget.period, account.budget.timezone, now
        )
        account.spent_nusd = 0

    def recover(self, ids: Sequence[str] | None = None, *, settle_open: bool = True) -> int:
        """Load limits set through the admin API and this period's spend, and settle every open
        reservation at its reserved amount. Returns how many it settled.

        A command that only shows the budgets, such as `switchyard budgets list`, passes
        `settle_open=False`, because an open reservation may belong to a call that a running
        gateway still has in flight, so it writes nothing and shows open reservations as
        reserved. Settling reads the events again under the write lock, so a settlement that
        lands between the two reads is never followed by one at the reserved amount."""
        settled = 0
        for budget_id in ids if ids is not None else list(self.accounts):
            account = self.accounts[budget_id]
            for row in self.store.query(
                "SELECT limit_nusd FROM budgets WHERE id = ?", (budget_id,)
            ):
                account.budget = replace(account.budget, limit_nusd=int(row["limit_nusd"]))
            spent, open_amounts = self._replay(account)
            if settle_open and open_amounts:
                with self.store.transaction() as conn:
                    spent, open_amounts = self._replay(account)
                    now = _iso(self.clock())
                    conn.executemany(
                        "INSERT INTO budget_events (budget_id, request_id, kind, amount_nusd, at) VALUES (?, ?, 'settle', ?, ?)",
                        [(budget_id, key, amount, now) for key, amount in open_amounts.items()],
                    )
                spent += sum(open_amounts.values())
                settled += len(open_amounts)
                open_amounts = {}
            account.spent_nusd = spent
            account.reserved_nusd = sum(open_amounts.values())
        return settled

    def _replay(self, account: _Account) -> tuple[int, dict[str, int]]:
        """One budget's spend in its current period from its events, with each reservation at
        its latest settlement, and the reservations that nothing has settled yet."""
        start = _iso(account.start)
        open_amounts: dict[str, int] = {}
        settlements: dict[str, tuple[int, str]] = {}
        adjusted = 0
        for row in self.store.query(
            "SELECT request_id, kind, amount_nusd, at FROM budget_events WHERE budget_id = ? ORDER BY id",
            (account.budget.id,),
        ):
            key, kind, amount = row["request_id"], row["kind"], int(row["amount_nusd"])
            if kind == "reserve":
                open_amounts[key] = amount
            elif kind == "settle":
                open_amounts.pop(key, None)
                settlements[key] = (amount, row["at"])
            elif kind == "adjust" and row["at"] >= start:
                adjusted += amount
        spent = adjusted + sum(amount for amount, at in settlements.values() if at >= start)
        return spent, open_amounts

    def in_scope(self, scope: Scope, *, local: bool, synthetic: bool) -> list[_Account]:
        return sorted(
            (
                a
                for a in self.accounts.values()
                if applies(a.budget, scope) and counts(a.budget, local=local, synthetic=synthetic)
            ),
            key=lambda a: a.budget.id,
        )

    async def reserve(
        self,
        key: str,
        scope: Scope,
        amount_nusd: int,
        *,
        local: bool = False,
        synthetic: bool = False,
    ) -> Reservation:
        """Hold `amount_nusd` on every budget in scope, or raise `BudgetExceeded` and hold nothing."""
        accounts = self.in_scope(scope, local=local, synthetic=synthetic)
        if not accounts or amount_nusd <= 0:
            return Reservation(key, (), max(0, amount_nusd))
        async with contextlib.AsyncExitStack() as stack:
            for account in accounts:
                await stack.enter_async_context(account.lock)
            now = self.clock()
            for account in accounts:
                self._roll(account, now)
                if amount_nusd > account.available_nusd:
                    raise BudgetExceeded(account.budget, amount_nusd, account.available_nusd)
            with self.store.transaction() as conn:
                conn.executemany(
                    "INSERT INTO budget_events (budget_id, request_id, kind, amount_nusd, at) VALUES (?, ?, 'reserve', ?, ?)",
                    [(a.budget.id, key, amount_nusd, _iso(now)) for a in accounts],
                )
            for account in accounts:
                account.reserved_nusd += amount_nusd
        return Reservation(key, tuple(a.budget.id for a in accounts), amount_nusd)

    async def settle(self, reservation: Reservation, actual_nusd: int) -> None:
        """Replace a reservation with what the call really cost, once."""
        if reservation.settled:
            return
        reservation.settled = True
        accounts = sorted(
            (self.accounts[b] for b in reservation.budgets if b in self.accounts),
            key=lambda a: a.budget.id,
        )
        if not accounts:
            return
        actual = max(0, actual_nusd)
        async with contextlib.AsyncExitStack() as stack:
            for account in accounts:
                await stack.enter_async_context(account.lock)
            now = _iso(self.clock())
            rows = [(a.budget.id, reservation.key, "settle", actual, now) for a in accounts]
            if actual > reservation.amount_nusd:
                rows += [
                    (a.budget.id, reservation.key, "overrun", actual - reservation.amount_nusd, now)
                    for a in accounts
                ]
            with self.store.transaction() as conn:
                conn.executemany(
                    "INSERT INTO budget_events (budget_id, request_id, kind, amount_nusd, at) VALUES (?, ?, ?, ?, ?)",
                    rows,
                )
            for account in accounts:
                account.reserved_nusd -= reservation.amount_nusd
                account.spent_nusd += actual

    def status(self, budget_id: str) -> dict[str, object]:
        account = self.accounts[budget_id]
        self._roll(account, self.clock())
        b = account.budget
        return {
            "id": b.id,
            "scope": b.scope,
            "period": b.period,
            "period_start": _iso(account.start),
            "period_end": _iso(account.end),
            "limit_nusd": b.limit_nusd,
            "spent_nusd": account.spent_nusd,
            "reserved_nusd": account.reserved_nusd,
            "soft_reached": account.spent_nusd + account.reserved_nusd >= b.soft_limit_nusd,
            "hard_reached": account.spent_nusd + account.reserved_nusd >= b.limit_nusd,
        }

    def exhausted(self, scope: Scope, *, synthetic: bool = False) -> list[Budget]:
        """Budgets in scope with nothing left for a paid call, which make paid models infeasible."""
        out: list[Budget] = []
        for account in self.in_scope(scope, local=False, synthetic=synthetic):
            self._roll(account, self.clock())
            if account.available_nusd <= 0:
                out.append(account.budget)
        return out
