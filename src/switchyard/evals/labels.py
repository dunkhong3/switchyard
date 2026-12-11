"""Labels a person gives answers by hand, which say whether the judge can be trusted (design section 14.5, H5).

`switchyard label start` shows answers that the gateway captured for an app,
one at a time, blind to the model that wrote them and in an order a seed
fixes, with exactly what the judge would read, which is the request's last
user message and the answer's text, and records each verdict as a label with
the source 'human' in the ledger's feedback table, where it also teaches the
router like any other label. `switchyard label judge` asks the judge for its
own grade of each answer a person labelled and it has not graded, and
`switchyard label report` compares the two, with their agreement, Cohen's
kappa, which is agreement corrected for what chance alone would give, and a
confusion matrix. The judge counts as calibrated against a person only at a
kappa of at least 0.6 over at least 30 answers, and below that its rubric
needs revising. The report compares the person with the agents' own verifier
in the same way.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.ext.asyncio import AsyncEngine

from switchyard.core.clock import utc_iso
from switchyard.core.judging import judge_context
from switchyard.core.types import CanonicalRequest, CanonicalResponse
from switchyard.execution.records import decompress
from switchyard.telemetry.ledger.schema import feedback, payloads, requests

LABELS = ("accept", "partial", "reject")
# The judge counts as calibrated against a person at this kappa or more, over this many answers.
CALIBRATED_KAPPA = 0.6
MIN_PAIRS = 30


@dataclass(frozen=True)
class Item:
    """One answer to label, with what the judge reads of its request."""

    request_id: str
    question: str
    answer: str
    # A private answer may be labelled here, but never sent to a judge off the machine.
    sensitivity: str = "internal"
    # The whole request as the judge's rubric reads it, which the label tool shows the person.
    context: str = ""


async def candidates(engine: AsyncEngine, app: str, version: str = "rubric_v3") -> list[Item]:
    """Every answered request of an app whose content was stored and whose answer has text,
    which is what the judge can grade, in the order of their IDs, each with what the rubric
    `version` reads of its request."""
    query = (
        select(
            requests.c.id, requests.c.sensitivity, payloads.c.request_zst, payloads.c.response_zst
        )
        .join(payloads, payloads.c.request_id == requests.c.id)
        .where(
            requests.c.app == app,
            requests.c.status == "ok",
            payloads.c.response_zst.is_not(None),
        )
        .order_by(requests.c.id)
    )
    async with engine.connect() as conn:
        rows = (await conn.execute(query)).all()
    items: list[Item] = []
    for request_id, sensitivity, request_zst, response_zst in rows:
        req = CanonicalRequest.model_validate(decompress(request_zst))
        answer = CanonicalResponse.model_validate(decompress(response_zst)).message.text()
        question = next((m.text() for m in reversed(req.messages) if m.role == "user"), "")
        if answer.strip():
            context = judge_context(req, version)
            items.append(Item(str(request_id), question, answer, str(sensitivity), context))
    return items


async def reasons(engine: AsyncEngine, source: str) -> dict[str, str | None]:
    """Each request's reason for its label from one source, which for the judge is the name of
    the rubric it graded with."""
    query = select(feedback.c.request_id, feedback.c.reason).where(feedback.c.source == source)
    async with engine.connect() as conn:
        return {str(r.request_id): r.reason for r in (await conn.execute(query)).all()}


def pick(items: list[Item], n: int, seed: int) -> list[Item]:
    """`n` items in an order the seed fixes, so a session that stops can go on where it was."""
    order = list(items)
    random.Random(seed).shuffle(order)
    return order[:n]


async def labels(engine: AsyncEngine, source: str) -> dict[str, str]:
    """Each request's label from one source, such as 'human' or 'judge'."""
    query = select(feedback.c.request_id, feedback.c.label).where(feedback.c.source == source)
    async with engine.connect() as conn:
        return {str(r.request_id): str(r.label) for r in (await conn.execute(query)).all()}


async def store(
    engine: AsyncEngine,
    request_id: str,
    label: str,
    now: datetime,
    *,
    source: str = "human",
    comment: str | None = None,
) -> None:
    """Record a verdict, replacing an earlier one from the same source, as the feedback route does.

    A person's verdict has the source 'human', while a model's review of the same
    answers has the source 'model_review', which checks the judge but never teaches
    the router, because it is one model's opinion rather than a person's.
    """
    if label not in LABELS:
        raise ValueError(f"a label is one of {', '.join(LABELS)}")
    row: dict[str, Any] = {
        "request_id": request_id,
        "source": source,
        "label": label,
        "score": None,
        "reason": "hand_label" if source == "human" else source,
        "comment": comment,
        "key_id": None,
        "created_at": utc_iso(now),
    }
    changed = {k: v for k, v in row.items() if k not in ("request_id", "source")}
    statement = (
        insert(feedback)
        .values(**row)
        .on_conflict_do_update(index_elements=["request_id", "source"], set_=changed)
    )
    async with engine.begin() as conn:
        await conn.execute(statement)


def kappa(pairs: Iterable[tuple[str, str]]) -> float | None:
    """Cohen's kappa for two raters' labels of the same answers, or None when chance alone
    would already explain all of their agreement."""
    pairs = list(pairs)
    if not pairs:
        return None
    total = len(pairs)
    observed = sum(a == b for a, b in pairs) / total
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(first[k] * second[k] for k in first) / total**2
    return None if expected == 1.0 else (observed - expected) / (1.0 - expected)


def compare(person: Mapping[str, str], other: Mapping[str, str]) -> dict[str, Any]:
    """How a second source's labels agree with a person's on the answers both labelled."""
    shared = sorted(set(person) & set(other))
    pairs = [(person[r], other[r]) for r in shared]
    accepted = [(a == "accept", b == "accept") for a, b in pairs]
    k = kappa(pairs)
    matrix = {
        mine: {theirs: sum(1 for a, b in pairs if (a, b) == (mine, theirs)) for theirs in LABELS}
        for mine in LABELS
    }
    return {
        "answers": len(pairs),
        "agreement": sum(a == b for a, b in pairs) / len(pairs) if pairs else None,
        "kappa": k,
        "kappa_accept": kappa((str(a), str(b)) for a, b in accepted),
        "confusion": matrix,
        "calibrated": k is not None and k >= CALIBRATED_KAPPA and len(pairs) >= MIN_PAIRS,
    }
