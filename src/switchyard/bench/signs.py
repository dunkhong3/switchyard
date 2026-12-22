"""Whether the signs of trouble mark the sessions that fail (M28).

The escalation policy moves an agent's session to a stronger model once its
signs of trouble reach a threshold, so it saves the most when those signs
mark the sessions that the cheap model would fail. An arm of E7 that pins
the cheap model can say whether they do, because its sessions play to their
end whatever they show, and the ledger keeps every request they sent. This
reads the last request of each such session, whose conversation holds every
step before it, counts its signs as the router would, and says for each sign
how often a failed session showed more of it than a solved one. It only
reads a finished run and the ledger, so it calls no model and spends nothing.
"""

from __future__ import annotations

import ast
import json
import sqlite3
from collections.abc import Collection
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from switchyard.bench.publish import write_report
from switchyard.bench.runs import Run, environment
from switchyard.core.config import EscalationConfig, SwitchyardConfig
from switchyard.core.types import CanonicalRequest
from switchyard.evals.stats import chance_above
from switchyard.execution.records import decompress
from switchyard.routing.escalation import Trouble, reasons, trouble
from switchyard.telemetry.ledger.db import sqlite_path

# The signs that a conversation shows by itself. Retries are left out, because only the
# gateway's memory of a session counts them.
SIGNS = ("tool_errors", "invalid_calls", "repeated_calls", "steps")
LAST_REQUEST = (
    "SELECT p.request_zst FROM requests r JOIN payloads p ON p.request_id = r.id "
    "WHERE r.session_id = ? AND p.redacted = 0 ORDER BY r.received_at DESC, r.id DESC LIMIT 1"
)


@dataclass(frozen=True)
class Alone:
    """An arm of E7 whose sessions one model played alone, and whether each was solved."""

    run_id: str
    arm: str
    model: str
    status: Any
    solved: dict[str, bool]
    thresholds: EscalationConfig


def read_arm(folder: Path, arm: str) -> Alone:
    """An arm of a finished run, or `ValueError` when its sessions cannot answer the question."""
    manifest: dict[str, Any] = json.loads((folder / "manifest.json").read_text())
    if manifest.get("experiment") != "e7" or manifest.get("status") == "unfinished":
        raise ValueError(f"{folder} is not a finished run of e7")
    run_id = str(manifest["run_id"])
    rows: list[dict[str, Any]] = [
        row
        for row in map(json.loads, (folder / "raw.jsonl").read_text().splitlines())
        if row["arm"] == arm and "captured" not in row
    ]
    models = sorted({str(m) for row in rows for m in row["models"] if m})
    if len(models) != 1:
        raise ValueError(
            f"the arm {arm} of {folder} used {len(models)} models, so its sessions do not say "
            "what one model does alone"
        )
    arms = cast(dict[str, Any], ast.literal_eval(str(manifest["settings"]["arms"])))
    escalation = arms.get("escalation", {}).get("app", {}).get("escalation", {})
    return Alone(
        run_id=run_id,
        arm=arm,
        model=models[0],
        status=manifest["status"],
        # A task that the run kept from an earlier one was played in that run's session.
        solved={f"{r.get('from_run', run_id)}-{arm}:{r['task']}": bool(r["passed"]) for r in rows},
        thresholds=EscalationConfig(**escalation),
    )


def last_troubles(ledger: Path, sessions: Collection[str]) -> dict[str, Trouble]:
    """The trouble that each session's conversation showed at its last request."""
    found: dict[str, Trouble] = {}
    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for session in sessions:
            row = conn.execute(LAST_REQUEST, (session,)).fetchone()
            if row is not None:
                found[session] = trouble(CanonicalRequest.model_validate(decompress(row[0])))
    return found


def compare(solved: list[Trouble], failed: list[Trouble]) -> dict[str, Any]:
    """For each sign, its mean in the solved and the failed sessions and how often a failed one
    shows more of it, a tie counting half, where one half says that the sign tells nothing."""
    out: dict[str, Any] = {}
    for sign in SIGNS:
        good = [float(getattr(t, sign)) for t in solved]
        bad = [float(getattr(t, sign)) for t in failed]
        more = chance_above(bad, good)
        out[sign] = {
            "solved_mean": sum(good) / len(good),
            "failed_mean": sum(bad) / len(bad),
            "failed_shows_more": {"value": more.estimate, "low": more.low, "high": more.high},
        }
    return out


def run_signs(
    config: SwitchyardConfig,
    folder: Path,
    *,
    arm: str = "always_cheap",
    root: Path = Path("results"),
) -> dict[str, Any]:
    alone = read_arm(folder, arm)
    ledger = sqlite_path(config.storage.db_url)
    if ledger is None or not ledger.exists():
        raise ValueError("the config names no ledger file, so the sessions cannot be read")
    found = last_troubles(ledger, alone.solved)
    if missing := len(alone.solved) - len(found):
        raise ValueError(f"the ledger no longer holds {missing} of the arm's sessions")
    solved = [found[s] for s, passed in alone.solved.items() if passed]
    failed = [found[s] for s, passed in alone.solved.items() if not passed]
    if not solved or not failed:
        raise ValueError("the arm needs both solved and failed sessions to compare")
    # `captured` tells `make reproduce` that this reads traffic only this machine has.
    run = Run("signs", root=root, settings={"captured": alone.run_id, "arm": arm})
    metrics: dict[str, Any] = {
        "run_id": alone.run_id,
        "arm": arm,
        "model": alone.model,
        "sessions": len(found),
        "solved": len(solved),
        "failed": len(failed),
        "signs": compare(solved, failed),
        "would_move": {
            "solved": sum(bool(reasons(t, alone.thresholds)) for t in solved),
            "failed": sum(bool(reasons(t, alone.thresholds)) for t in failed),
        },
    }
    summary = run.finish(alone.status, metrics, environment_=environment())
    write_report(run.folder, summary)
    return summary
