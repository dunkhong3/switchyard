"""The spend guard, which every paid call made while developing goes through (design rule 1 and section 14.3).

A paid call needs `SWITCHYARD_ALLOW_PAID=1` and a dev budget above zero.
Before the call the guard reserves its worst-case cost against the smaller
of what this run may still spend and what is left of the dev budget, and it
refuses the call when that does not fit. Real spend is kept in
`var/dev_spend.json`, which is updated under a file lock, so the budget
holds across runs and across processes that share the file. Amounts are
whole nanodollars, like everywhere else.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from filelock import FileLock

from switchyard.core.errors import SpendRefused
from switchyard.cost.catalog import CatalogEntry
from switchyard.cost.money import TOKENS_PER_MTOK, format_usd, usd_to_nusd

DEFAULT_PATH = Path("var/dev_spend.json")


def budget_nusd(env: Mapping[str, str]) -> int:
    try:
        return usd_to_nusd(Decimal(env.get("SWITCHYARD_DEV_BUDGET_USD", "0") or "0"))
    except ArithmeticError:
        return 0


def worst_case_nusd(entry: CatalogEntry, *, input_tokens: int, max_output_tokens: int) -> int:
    """The most a call can cost, with every input token written at the dearest cache rate."""
    if not entry.price.priced:
        return 0
    p_in, p_out = entry.price.tier_for(input_tokens)
    dearest = max([Decimal(1), *entry.cache.write_multipliers.values()])
    usd = (p_in * dearest * input_tokens + p_out * max_output_tokens) / TOKENS_PER_MTOK
    return usd_to_nusd(usd)


@dataclass
class Reservation:
    nusd: int
    settled: bool = False


@dataclass
class SpendGuard:
    """One run's view of the dev budget, with its own cap and reservations held in memory."""

    env: Mapping[str, str]
    run_cap_nusd: int | None = None
    path: Path = DEFAULT_PATH
    run_id: str = "run"
    run_spent_nusd: int = 0
    outstanding_nusd: int = 0
    refusals: int = 0
    _lock: FileLock = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = FileLock(str(self.path) + ".lock", timeout=30)

    def blocked(self) -> str | None:
        if self.env.get("SWITCHYARD_ALLOW_PAID") != "1":
            return "paid calls need SWITCHYARD_ALLOW_PAID=1"
        if budget_nusd(self.env) <= 0:
            return "paid calls need SWITCHYARD_DEV_BUDGET_USD above zero"
        return None

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"spent_nusd": 0, "runs": {}}
        data: dict[str, Any] = json.loads(self.path.read_text() or "{}")
        data.setdefault("spent_nusd", 0)
        data.setdefault("runs", {})
        return data

    def spent_nusd(self) -> int:
        with self._lock:
            return int(self._read()["spent_nusd"])

    def headroom_nusd(self) -> int:
        """What may still be reserved, which is the smaller of the run's cap and the budget left."""
        left = budget_nusd(self.env) - self.spent_nusd() - self.outstanding_nusd
        if self.run_cap_nusd is not None:
            left = min(left, self.run_cap_nusd - self.run_spent_nusd - self.outstanding_nusd)
        return left

    def reserve(self, worst_nusd: int) -> Reservation:
        """Hold a paid call's worst case, or raise `SpendRefused` without calling anything."""
        reason = self.blocked()
        if reason is None and worst_nusd > self.headroom_nusd():
            reason = (
                f"a call that may cost ${format_usd(worst_nusd)} does not fit in the "
                f"${format_usd(max(0, self.headroom_nusd()))} left"
            )
        if reason is not None:
            self.refusals += 1
            raise SpendRefused(reason)
        self.outstanding_nusd += worst_nusd
        return Reservation(worst_nusd)

    def settle(self, reservation: Reservation, actual_nusd: int) -> None:
        """Record what the call really cost and free its reservation."""
        if reservation.settled:
            return
        reservation.settled = True
        self.outstanding_nusd -= reservation.nusd
        self.run_spent_nusd += actual_nusd
        with self._lock:
            data = self._read()
            data["spent_nusd"] = int(data["spent_nusd"]) + actual_nusd
            runs: dict[str, int] = data["runs"]
            runs[self.run_id] = int(runs.get(self.run_id, 0)) + actual_nusd
            data["updated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
            tmp.replace(self.path)

    def release(self, reservation: Reservation) -> None:
        """Free a reservation whose call never happened."""
        self.settle(reservation, 0)
