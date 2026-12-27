"""How long each hosted model takes, worked out from the ledger's own rows (design section 10.5).

A call's time is taken as a straight line in the tokens that the model
wrote, where the line starts at the time to the first token and rises by a
fixed time for every token after it. The gateway fits one line to the last
answers of each model from each provider, reading them from the ledger when
it starts and adding each new one as it arrives, so a provider that slows
down is noticed within a few dozen calls. The router reads the line from
its snapshot like any other live state, so a decision costs what it did and
a replay of it still comes out the same.

Until a model has enough answers its catalog `latency_prior` stands, and
after that the prior still counts as three calls among the others. They
matter only when the answers were all about equally long, which says how
long such an answer takes but not how much longer a long one would.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from sqlalchemy import func, select

from switchyard.routing.latency import Speed, catalog_speed
from switchyard.telemetry.ledger.schema import attempts, requests

if TYPE_CHECKING:
    from switchyard.cost.catalog import Catalog
    from switchyard.execution.gateway import Gateway

# How many of a model's last answers its line is fitted to, how many it needs before the line
# replaces the prior, and after how many new ones it is fitted again.
WINDOW = 50
LEAST = 20
REFIT_EVERY = 10
# The lengths, in tokens, of the three calls that the prior counts as.
PRIOR_CALLS = (0.0, 250.0, 1000.0)
# How many of the ledger's newest calls a starting gateway looks through.
LOOK_BACK = 50_000
ROUNDS = 12


@dataclass(frozen=True)
class Answer:
    """One finished call, with the tokens that the model wrote and when they came."""

    tokens: int
    total_ms: float
    ttft_ms: float | None = None


def fit(answers: Sequence[Answer], prior: Speed) -> Speed:
    """The line that keeps the sum of relative errors smallest, which passes through the middle of
    the calls, so one that hung for a minute moves it no more than one that was a little slow.

    A streamed call also says when its first token came, which counts as a call with no tokens
    after it. The smallest sum is found by weighted least squares, where each round weighs every
    call by one over its last error.
    """
    first = [a.ttft_ms for a in answers if a.ttft_ms is not None and a.ttft_ms > 0]
    per_token = 1000.0 / prior.output_tps
    x = np.array([*(a.tokens for a in answers), *(0.0 for _ in first), *PRIOR_CALLS], dtype=float)
    y = np.array(
        [
            *(a.total_ms for a in answers),
            *first,
            *(prior.ttft_ms + per_token * n for n in PRIOR_CALLS),
        ],
        dtype=float,
    )
    start = prior.ttft_ms
    for _ in range(ROUNDS):
        line = np.maximum(start + per_token * x, 1.0)
        w = 1.0 / (np.maximum(np.abs(y - line), 0.02 * line) * line)
        s, sx, sy = float(w.sum()), float(w @ x), float(w @ y)
        sxx, sxy = float(w @ (x * x)), float(w @ (x * y))
        # The prior's three calls differ in length, so this is never zero.
        per_token = max((s * sxy - sx * sy) / (s * sxx - sx * sx), 1e-3)
        start = max((sy - per_token * sx) / s, 1.0)
    return Speed(ttft_ms=round(start, 1), output_tps=round(1000.0 / per_token, 1))


@dataclass
class _Recent:
    answers: deque[Answer] = field(default_factory=lambda: deque[Answer](maxlen=WINDOW))
    speed: Speed | None = None
    since: int = 0


@dataclass
class Speeds:
    """The line of each hosted model from each provider, fitted to its last answers."""

    catalog: Catalog
    recent: dict[tuple[str, str], _Recent] = field(
        default_factory=lambda: dict[tuple[str, str], _Recent]()
    )

    def observe(self, provider_id: str, model: str, answer: Answer) -> None:
        """Add one finished call, and fit the line again after every tenth."""
        if answer.tokens <= 0 or answer.total_ms <= 0:
            return
        found = self.recent.setdefault((provider_id, model), _Recent())
        found.answers.append(answer)
        found.since += 1
        if len(found.answers) >= LEAST and (found.speed is None or found.since >= REFIT_EVERY):
            found.speed = fit(found.answers, catalog_speed(self.catalog.get(model)))
            found.since = 0

    def get(self, provider_id: str, model: str) -> Speed | None:
        """The model's speed as the ledger has it, or None while it has too few answers to say."""
        found = self.recent.get((provider_id, model))
        return found.speed if found is not None else None


async def load_speeds(gw: Gateway) -> int:
    """Fit every hosted model's line to its last answers in the ledger, and return how many it read.

    Request ids sort by the time they were made, so the newest calls come from the end of the
    primary key and a ledger of any size takes the same time to read.
    """
    newest = (
        select(
            attempts.c.request_id,
            attempts.c.n,
            attempts.c.backend_id,
            attempts.c.model,
            attempts.c.status,
            attempts.c.output_tokens,
            attempts.c.total_ms,
            attempts.c.ttft_ms,
        )
        .order_by(attempts.c.request_id.desc(), attempts.c.n.desc())
        .limit(LOOK_BACK)
        .subquery()
    )
    place = func.row_number().over(
        partition_by=(newest.c.backend_id, newest.c.model),
        order_by=(newest.c.request_id.desc(), newest.c.n.desc()),
    )
    ranked = (
        select(newest, place.label("place"))
        .join(requests, requests.c.id == newest.c.request_id)
        .where(
            newest.c.status == "ok",
            newest.c.output_tokens > 0,
            newest.c.total_ms > 0,
            requests.c.usage_estimated == 0,
        )
        .subquery()
    )
    q = select(ranked).where(ranked.c.place <= WINDOW).order_by(ranked.c.place.desc())
    async with gw.db.connect() as conn:
        rows = (await conn.execute(q)).all()
    hosted = {p.id for p in gw.config.providers if not p.local}
    read = 0
    for row in rows:
        if row.backend_id in hosted and row.model in gw.catalog:
            answer = Answer(row.output_tokens, row.total_ms, row.ttft_ms)
            gw.speeds.observe(row.backend_id, row.model, answer)
            read += 1
    return read
