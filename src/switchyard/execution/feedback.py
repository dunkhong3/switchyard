"""Feedback on answers, from clients, verifiers and judges, and the signals the gateway infers itself.

`POST /v1/feedback` labels an answer 'accept', 'reject' or 'partial', with an
optional score from 0 to 1, a source and a short reason code (design section
5.8), and the same request and source sent again replaces the first label.
The gateway also infers one label itself (design section 14.8). When a
session sends the same request again within a minute, which is what a user
does when they ask for another answer, the answer before it is labelled a
reject with the source 'implicit'. A parse error that the client reports
comes in through the route like any other label.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING, Any

from sqlalchemy.dialects.sqlite import insert

from switchyard.core.clock import utc_iso
from switchyard.telemetry.ledger.schema import feedback

if TYPE_CHECKING:
    from switchyard.execution.gateway import Gateway

LABELS = ("accept", "reject", "partial")
SOURCES = ("user", "app", "verifier", "judge", "implicit")
REPEAT_WINDOW_S = 60.0
# A label's value as a reward, which estimators and the bandit learn from.
REWARD = {"accept": 1.0, "partial": 0.5, "reject": 0.0}


async def record(
    gw: Gateway,
    *,
    request_id: str,
    source: str,
    label: str,
    score: float | None = None,
    reason: str | None = None,
    comment: str | None = None,
    key_id: str | None = None,
) -> dict[str, Any]:
    """Store one label, replacing an earlier one from the same source for the same request."""
    row: dict[str, Any] = {
        "request_id": request_id,
        "source": source,
        "label": label,
        "score": score,
        "reason": reason,
        "comment": comment,
        "key_id": key_id,
        "created_at": utc_iso(gw.clock.now()),
    }
    changed = {k: v for k, v in row.items() if k not in ("request_id", "source")}
    statement = (
        insert(feedback)
        .values(**row)
        .on_conflict_do_update(index_elements=["request_id", "source"], set_=changed)
    )
    async with gw.db.begin() as conn:
        await conn.execute(statement)
    return row


@dataclass
class RepeatWatch:
    """Each session's last answered request, so a repeat soon after marks that answer rejected."""

    window_s: float = REPEAT_WINDOW_S
    max_sessions: int = 50_000
    _last: OrderedDict[str, tuple[str, str, float]] = field(
        default_factory=lambda: OrderedDict[str, tuple[str, str, float]]()
    )

    def observe(
        self, session: str, fingerprint: str, request_id: str, now: float, *, answered: bool
    ) -> str | None:
        """Note a finished request, and return the earlier request it repeats, if any."""
        earlier = self._last.get(session)
        repeated = (
            earlier[1]
            if earlier is not None
            and earlier[0] == fingerprint
            and now - earlier[2] <= self.window_s
            else None
        )
        if answered:
            self._last[session] = (fingerprint, request_id, now)
            self._last.move_to_end(session)
            while len(self._last) > self.max_sessions:
                self._last.popitem(last=False)
        return repeated


@dataclass
class AuditBudget:
    """The judge's audit spend today, and whether an audit is running now (design section 14.8)."""

    day: date | None = None
    spent_nusd: int = 0
    running: bool = False

    def allows(self, today: date, cap_nusd: int) -> bool:
        if self.day != today:
            self.day, self.spent_nusd = today, 0
        return not self.running and self.spent_nusd < cap_nusd


@dataclass
class ExplorationSpend:
    """What exploration spent today above the greedy choices, by app (design section 7.9).

    It lives in memory, so a restart forgets today's spend and the day's budget
    can be spent once more, which costs at most one more day's budget.
    """

    day: date | None = None
    spent: dict[str, float] = field(default_factory=lambda: dict[str, float]())

    def _roll(self, today: date) -> None:
        if self.day != today:
            self.day, self.spent = today, {}

    def remaining(self, app: str, today: date, budget_usd: float) -> float:
        self._roll(today)
        return budget_usd - self.spent.get(app, 0.0)

    def charge(self, app: str, today: date, usd: float) -> None:
        self._roll(today)
        self.spent[app] = self.spent.get(app, 0.0) + usd


def infer_reject(gw: Gateway, earlier: str) -> None:
    """Label an earlier answer rejected in the background, because its question came again."""

    async def run() -> None:
        try:
            await record(
                gw,
                request_id=earlier,
                source="implicit",
                label="reject",
                reason="repeated_within_60s",
            )
        except Exception as exc:  # a lost implicit label costs a little learning, nothing more
            gw.log.warning("feedback.implicit_failed", error=type(exc).__name__)

    task = asyncio.create_task(run())
    gw.background.add(task)
    task.add_done_callback(gw.background.discard)
