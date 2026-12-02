"""Budgets, their periods and what counts against them (design section 11.1).

A budget has a scope, which is `global`, `app:<name>`, `key:<id>` or
`lease:<id>`, and a request must fit every budget in its scope at once. A
key may also name budgets directly. The period is a day, a week starting on
Monday, or a month, each starting at midnight in the budget's own time zone,
or the life of a lease. Only the cash cost of API calls counts, unless a
budget asks for local GPU cost with `count_local`, which is sunk for an
owned or rented GPU, or for the synthetic cost of fake models with
`count_synthetic`, which budget tests and the simulator set, so runs on fake
models never use up a real budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

from switchyard.core.config import BudgetConfig
from switchyard.cost.money import usd_to_nusd

FOREVER = (datetime(1970, 1, 1, tzinfo=UTC), datetime(9999, 1, 1, tzinfo=UTC))


@dataclass(frozen=True)
class Budget:
    id: str
    scope: str
    period: str
    limit_nusd: int
    soft_limit_pct: float = 80.0
    on_soft: str = "notify"
    on_hard: str = "local_only"
    count_local: bool = False
    count_synthetic: bool = False
    timezone: str = "America/Los_Angeles"

    @classmethod
    def from_config(cls, cfg: BudgetConfig) -> Budget:
        return cls(
            id=cfg.id,
            scope=cfg.scope,
            period=cfg.period,
            limit_nusd=usd_to_nusd(Decimal(repr(cfg.limit_usd))),
            soft_limit_pct=cfg.soft_limit_pct,
            on_soft=cfg.on_soft,
            on_hard=cfg.on_hard,
            count_local=cfg.count_local,
            count_synthetic=cfg.count_synthetic,
            timezone=cfg.timezone,
        )

    @property
    def soft_limit_nusd(self) -> int:
        return int(self.limit_nusd * self.soft_limit_pct / 100.0)


def period_bounds(period: str, timezone: str, now: datetime) -> tuple[datetime, datetime]:
    """The start and end in UTC of the period that holds `now`, with boundaries at local midnight."""
    if period == "lease":
        return FOREVER
    zone = ZoneInfo(timezone)
    local = now.astimezone(zone)
    midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
    if period == "day":
        start, end = midnight, midnight + timedelta(days=1)
    elif period == "week":
        start = midnight - timedelta(days=local.weekday())
        end = start + timedelta(days=7)
    elif period == "month":
        start = midnight.replace(day=1)
        end = (start + timedelta(days=32)).replace(day=1)
    else:
        raise ValueError(f"unknown budget period {period!r}")
    # Adding days to these times moves the local wall clock, so a day across a
    # daylight-saving change, which is 23 or 25 hours long, still ends at local midnight.
    return start.astimezone(UTC), end.astimezone(UTC)


@dataclass(frozen=True)
class Scope:
    """Who a request is for, which decides the budgets it must fit."""

    app: str
    key_id: str
    lease_id: str | None = None
    key_budgets: tuple[str, ...] = field(default_factory=tuple)


def applies(budget: Budget, scope: Scope) -> bool:
    if budget.id in scope.key_budgets:
        return True
    kind, _, name = budget.scope.partition(":")
    if kind == "global":
        return True
    if kind == "app":
        return name == scope.app
    if kind == "key":
        return name == scope.key_id
    if kind == "lease":
        return scope.lease_id is not None and name == scope.lease_id
    return False


def counts(budget: Budget, *, local: bool, synthetic: bool) -> bool:
    """Whether a call of this kind spends from the budget at all."""
    if local and not budget.count_local:
        return False
    return not (synthetic and not budget.count_synthetic)
