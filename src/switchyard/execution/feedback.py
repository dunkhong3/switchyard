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
promoted (design section 7.5). A label counts under the task, the model that
answered and the prompt family of the request it labels, and one that
replaces an earlier one takes the earlier one's place, so an app that reports
what it accepted moves routing at once. The labels of one session count as
one, because an agent that reports how a task ended labels every step of the
session with the same outcome (ADR 0044), and a model that answered only some
of the steps has only that part of it. A request whose task is unknown, such
as one pinned to a model without a task hint, leaves the prior alone, because
its label cannot say which task it is evidence for. Only a model's recent
labels on a role count, by when the labelled answers were asked for.

What a session counts for is always worked out from the ledger's own rows, by
the `_sessions` function, for every session when the gateway starts and for
the one session that a new label belongs to. So a gateway that restarts
predicts exactly what it would have predicted had it kept running, whatever
the order in which the labels came and however often one was replaced.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import date
from math import fsum
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    ColumnElement,
    Integer,
    and_,
    case,
    cast,
    exists,
    func,
    not_,
    or_,
    select,
    true,
)
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.ext.asyncio import AsyncConnection

from switchyard.core.clock import utc_iso
from switchyard.routing.predictors.base import SessionLabels
from switchyard.routing.predictors.prior import ruled_stats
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


# A session on one role, by its name, its task and its prompt family.
SessionRole = tuple[str, str, str | None]
# The sessions that one step of the event loop counts, so that a large ledger holds up no request.
COUNTED_AT_ONCE = 1000


async def load_labels(gw: Gateway) -> int:
    """Count every label in the ledger afresh, but a review's, and return how many sessions have
    one. The new sums take the place of the old ones only once they are whole."""
    async with gw.label_lock:
        await gw.ledger.drain()
        async with gw.db.connect() as conn:
            found = await _sessions(conn, apart=_apart(gw))
        stats = ruled_stats(gw.config.router.prior)
        stats.lapse(gw.clock.now().date())
        for n, (session, labels) in enumerate(found.items()):
            if n % COUNTED_AT_ONCE == 0:
                await asyncio.sleep(0)
            stats.put(*session, labels)
        gw.prior.stats = stats
    return len(found)


def _apart(gw: Gateway) -> ColumnElement[bool]:
    """Which labels count by themselves, which are those on a request without a session, or all
    of them when the config says so."""
    return requests.c.session_id.is_(None) if gw.label_stats.per_session else true()


async def _sessions(
    conn: AsyncConnection, *where: ColumnElement[bool], apart: ColumnElement[bool]
) -> dict[SessionRole, SessionLabels]:
    """What the labelled requests that `where` chooses count for, by session and role, with the
    steps that each model answered in it, whether or not a step has a label, because a label on
    one step says nothing of who answered the others.

    A step counts when it has a label itself or had ended by the time the last
    labelled one began. Every such step is in the ledger when that label
    arrives, and a later one never changes what the session counts for, so the
    answer is the same whenever it is worked out. A label that counts by itself
    is a session of its own, named by its request and its source.
    """
    r, f = requests.c, feedback.c
    teaches = f.source.not_in(REVIEW_SOURCES)
    labelled = (r.task.is_not(None), r.final_model.is_not(None), teaches, *where)
    named = r.app + ":" + r.session_id
    role = (r.task, r.prompt_family)
    by_label = (
        case((apart, r.id + " " + f.source), else_=named),
        *(*role, r.final_model, f.label, f.score),
    )
    labels = (
        select(*by_label, func.count(), func.max(r.received_at))
        .join(feedback, f.request_id == r.id)
        .where(*labelled)
        .group_by(*by_label)
    )
    last = (
        select(r.app, r.session_id, *role, func.max(r.received_at).label("began"))
        .join(feedback, f.request_id == r.id)
        .where(*labelled, not_(apart))
        .group_by(r.app, r.session_id, *role)
        .subquery()
    )
    # The ledger rounds a step's start and its length to milliseconds, so the end of one and the
    # start of the next can cross by one.
    ended = _millis(r.received_at) + func.coalesce(r.total_ms, 0) <= _millis(last.c.began) + 1
    by_model = (named, *role, r.final_model)
    steps = (
        select(*by_model, func.count())
        .join(
            last,
            and_(
                r.app == last.c.app,
                r.session_id == last.c.session_id,
                r.task == last.c.task,
                r.prompt_family.is_not_distinct_from(last.c.prompt_family),
                r.received_at <= last.c.began,
            ),
        )
        .where(
            r.status == "ok",
            r.final_model.is_not(None),
            or_(ended, exists().where(f.request_id == r.id, teaches)),
        )
        .group_by(*by_model)
    )
    values: dict[SessionRole, dict[str, list[tuple[float, int]]]] = {}
    at: dict[SessionRole, str] = {}
    for session, task, family, model, label, score, n, began in (await conn.execute(labels)).all():
        key = (session, task, family)
        values.setdefault(key, {}).setdefault(model, []).append((label_value(label, score), n))
        at[key] = max(began, at.get(key, ""))
    answered: dict[SessionRole, dict[str, int]] = {}
    for session, task, family, model, n in (await conn.execute(steps)).all():
        answered.setdefault((session, task, family), {})[model] = n
    return {
        key: SessionLabels(
            {m: (fsum(v * n for v, n in of), sum(n for _, n in of)) for m, of in by.items()},
            answered.get(key, {}),
            at[key],
        )
        for key, by in values.items()
    }


def _millis(at: ColumnElement[str]) -> ColumnElement[int]:
    """A time of the ledger in whole milliseconds, which SQLite has no function for."""
    return cast(func.strftime("%s", at), Integer) * 1000 + cast(func.substr(at, 21, 3), Integer)


async def _count(gw: Gateway, request_id: str) -> None:
    """Count the session of a labelled request again, or the request alone when it has none.

    A label may arrive before the ledger's writer has stored its request, and
    the steps before it, so what waits is written first.
    """
    r = requests.c
    async with gw.label_lock:
        await gw.ledger.drain()
        async with gw.db.connect() as conn:
            q = select(r.app, r.session_id, r.task, r.prompt_family).where(r.id == request_id)
            row = (await conn.execute(q)).first()
            if row is None:
                return
            of = [r.id == request_id]
            if row.session_id is not None and gw.label_stats.per_session:
                of = [
                    r.app == row.app,
                    r.session_id == row.session_id,
                    r.task == row.task,
                    r.prompt_family.is_not_distinct_from(row.prompt_family),
                ]
            found = await _sessions(conn, *of, apart=_apart(gw))
        for session, labels in found.items():
            gw.label_stats.put(*session, labels)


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
    and count its session again."""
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
    await _count(gw, request_id)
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
