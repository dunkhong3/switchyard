"""Telling the router how the sessions of a finished run of E7 ended (M32).

AgentLoop grades every task it plays and keeps the grade to itself, so the
router goes on sending a role to a model that fails at it. This labels every
request of a run's sessions with how the session's task ended, through
`POST /v1/feedback` as any app would, and with the source 'verifier', because
AgentLoop's grader is code that checked the result. It is a command of its
own rather than a part of a run, because the labels stay in the ledger that
the config names and move the routing of every app that uses it, so a run
teaches the router only when someone asks for it.

A label says something about an agent's role only when its request was stored
with a task and a prompt family, and a request that names its model is stored
with no family (ADR 0043), so an arm that was pinned to its model is refused
rather than labelled in vain. It calls no model.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Collection
from contextlib import closing
from pathlib import Path
from typing import Any

from switchyard.bench.resume import finished, session_of
from switchyard.core.config import SwitchyardConfig
from switchyard.cost.catalog import Catalog
from switchyard.evals.inprocess import in_process
from switchyard.telemetry.ledger.db import sqlite_path

ANSWERED = (
    "SELECT id, task, prompt_family, final_model FROM requests "
    "WHERE session_id = ? AND status = 'ok' ORDER BY id"
)


def outcome_label(request_id: str, solved: bool) -> dict[str, str]:
    """What tells the gateway how the task that a request was a step of ended."""
    return {
        "request_id": request_id,
        "label": "accept" if solved else "reject",
        "source": "verifier",
        "reason": "task_solved" if solved else "task_failed",
    }


async def teach(
    config: SwitchyardConfig, catalog: Catalog, folder: Path, arms: Collection[str]
) -> list[dict[str, Any]]:
    """Label every request of the named arms' sessions with how its task ended, and return what
    each arm taught. Nothing is labelled unless every one of those sessions can teach."""
    ledger = sqlite_path(config.storage.db_url)
    if ledger is None or not ledger.exists():
        raise ValueError("the config names no ledger file, so no session can be labelled")
    manifest, rows = finished(folder)
    if absent := [arm for arm in arms if arm not in {row["arm"] for row in rows}]:
        raise ValueError(f"{folder} has no session of {', '.join(absent)}")
    taught = {arm: {"arm": arm, "sessions": 0, "solved": 0, "requests": 0} for arm in arms}
    models: dict[str, set[str]] = {arm: set() for arm in arms}
    families: dict[str, set[str]] = {arm: set() for arm in arms}
    labels: list[dict[str, str]] = []
    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for row in rows:
            arm = str(row["arm"])
            if arm not in taught:
                continue
            session = session_of(str(manifest["run_id"]), row)
            requests = conn.execute(ANSWERED, (session,)).fetchall()
            if not requests:
                raise ValueError(f"the ledger does not hold the session {session}")
            if any(task is None or family is None for _, task, family, _ in requests):
                raise ValueError(
                    f"the arm {arm} was pinned to its model, so its requests have no prompt "
                    "family and a label on them says nothing about the role they were for"
                )
            solved = bool(row["passed"])
            taught[arm]["sessions"] += 1
            taught[arm]["solved"] += solved
            taught[arm]["requests"] += len(requests)
            models[arm] |= {str(r[3]) for r in requests}
            families[arm] |= {str(r[2]) for r in requests}
            labels += [outcome_label(str(r[0]), solved) for r in requests]
    async with in_process(config, catalog, dict(os.environ)) as client:
        for label in labels:
            (await client.post("/v1/feedback", json=label)).raise_for_status()
    return [
        {**found, "models": sorted(models[arm]), "families": len(families[arm])}
        for arm, found in taught.items()
    ]
