"""Feedback on answers, from clients, verifiers and judges, and the signals the gateway infers itself.

`POST /v1/feedback` labels an answer 'accept', 'reject' or 'partial', with an
optional score from 0 to 1, a source and a short reason code (design section
5.8), and the same request and source sent again replaces the first label.
The gateway also infers one label itself (design section 14.8). When a
session sends the same request again within a minute, which is what a user
does when they ask for another answer, the answer before it is labelled a
reject with the source 'implicit'. A parse error that the client reports
comes in through the route like any other label.

Every label also moves the prior predictor, which is the router's estimate of
each model's acceptance rate for each task before any learned predictor is
promoted (design section 7.5). The gateway adds every stored label to the
prior's counts when it starts and each new label as it arrives, under the
task, the model that answered and the prompt family of the request it labels,
and a label that replaces an earlier one takes the earlier one's place, so an
app that reports what it accepted moves routing at once. The labels of one
session count as one, because an agent that reports how a task ended labels
every step of the session with the same outcome (ADR 0044). A request whose task
is unknown, such as one pinned to a model without a task hint, leaves the
prior alone, because its label cannot say which task it is evidence for.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING, Any

from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert

from switchyard.core.clock import utc_iso
from switchyard.telemetry.ledger.schema import feedback, requests

if TYPE_CHECKING:
    from switchyard.execution.gateway import Gateway

LABELS = ("accept", "reject", "partial")
SOURCES = ("user", "app", "verifier", "judge", "implicit")
REPEAT_WINDOW_S = 60.0
# A label's value as a reward, which estimators and the bandit learn from.
REWARD = {"accept": 1.0, "partial": 0.5, "reject": 0.0}


def label_value(label: str, score: float | None) -> float:
    """A label as an acceptance score between 0 and 1, which is its own score when it has one."""
    return float(score) if score is not None else REWARD[label]


# Sources whose labels only check the judge, such as a model's own review of answers, which
# would otherwise teach the router one model's opinion as if it were a verdict.
REVIEW_SOURCES = ("model_review",)


async def load_labels(gw: Gateway) -> int:
    """Add every stored label to the prior's counts, but a review's, and return how many it added."""
    q = (
        select(
            feedback.c.label,
            feedback.c.score,
            requests.c.task,
            requests.c.final_model,
            requests.c.prompt_family,
            requests.c.app,
            requests.c.session_id,
        )
        .join(requests, requests.c.id == feedback.c.request_id)
        .where(
            requests.c.task.is_not(None),
            requests.c.final_model.is_not(None),
            feedback.c.source.not_in(REVIEW_SOURCES),
        )
    )
    async with gw.db.connect() as conn:
        found = (await conn.execute(q)).all()
    for label, score, task, model, family, app, session in found:
        gw.label_stats.add(
            model=model,
            task=task,
            family=family,
            label=label_value(label, score),
            session=_session(app, session),
        )
    return len(found)


def _session(app: str, session_id: str | None) -> str | None:
    """The session a label belongs to, named with its app, because two apps may name theirs alike."""
    return None if session_id is None else f"{app}:{session_id}"


async def _labelled(gw: Gateway, request_id: str) -> dict[str, Any] | None:
    """What a label on a request is evidence for, which is its task, the model that answered,
    its prompt family and its session, or None when its task is not known.

    A label may arrive before the ledger's writer has stored its request, so a
    request that is not there yet is looked for again after one flush.
    """
    q = select(
        requests.c.task,
        requests.c.final_model,
        requests.c.prompt_family,
        requests.c.app,
        requests.c.session_id,
    ).where(requests.c.id == request_id)
    row = None
    for flushed in (False, True):
        if flushed:
            await gw.ledger.flush()
        async with gw.db.connect() as conn:
            row = (await conn.execute(q)).first()
        if row is not None:
            break
    if row is None or row.task is None or row.final_model is None:
        return None
    return {
        "task": row.task,
        "model": row.final_model,
        "family": row.prompt_family,
        "session": _session(row.app, row.session_id),
    }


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
    """Store one label, replacing an earlier one from the same source for the same request,
    and move the prior's counts to match."""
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
    earlier = select(feedback.c.label, feedback.c.score).where(
        feedback.c.request_id == request_id, feedback.c.source == source
    )
    async with gw.db.begin() as conn:
        before = (await conn.execute(earlier)).first()
        await conn.execute(statement)
    labelled = await _labelled(gw, request_id)
    if labelled is not None:
        if before is not None:
            gw.label_stats.remove(**labelled, label=label_value(before.label, before.score))
        gw.label_stats.add(**labelled, label=label_value(label, score))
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

    The gateway saves it with its other state every few seconds and reads it
    back when it starts, so a restart spends at most what the last few seconds
    added again, rather than the whole day's budget.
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
