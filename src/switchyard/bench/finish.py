"""Whether a finish check would catch the sessions that a cheap model ends too early (M33).

An arm of E7 that one model played alone says how each of its sessions ended,
and the ledger keeps the last request of each with the answer that ended it.
This asks finish checks about those answers, through the function that the
gateway itself calls, so what it measures is what a live session would meet.
The checks are compared on one set of tasks, and the best of them is asked
about another set that had no part in the choice.

It also works out what the cheap model, the check and the model to beat would
do together. At best each session that the check moves is solved, and it
costs what the cheap model and the check cost, the reading of the whole
conversation by the model that takes over, and that model's own steps for the
rest of the work, which are the ones it took on that task beyond those that
were already made. A live run is worth its price only when even this best case
matches the model to beat for less money, and the rules for that and for the
choice are fixed here, so nobody can pick them after seeing the numbers.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Collection, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from switchyard.bench.agents import any_paid, any_real
from switchyard.bench.publish import write_report
from switchyard.bench.resume import finished, session_of
from switchyard.bench.runs import Run, environment
from switchyard.core.clock import Deadline
from switchyard.core.config import FinishCheckConfig, SwitchyardConfig
from switchyard.core.finishing import finish_prompt
from switchyard.core.rng import request_rng
from switchyard.core.types import CanonicalRequest, CanonicalResponse
from switchyard.cost.catalog import Catalog, CatalogEntry
from switchyard.cost.estimate import api_cost
from switchyard.cost.money import usd_to_nusd
from switchyard.evals.spend import SpendGuard, worst_case_nusd
from switchyard.execution.attempts import RunCtx
from switchyard.execution.finish import check_finish
from switchyard.execution.gateway import Gateway
from switchyard.execution.plan import EVAL_APP, targets_for
from switchyard.execution.records import decompress
from switchyard.telemetry.ledger.db import sqlite_path

PASSES = 3
AT_ONCE = 8
TIMEOUT_S = 180.0
# How far below the model to beat the sessions may end up, as a share of them, which is the
# allowance that the model to beat was itself chosen with (ADR 0043).
SHORT = 0.05
# The fewest steps a moved session still takes, one that does what was left and one that ends.
LEAST_STEPS = 2
LAST_ANSWER = (
    "SELECT p.request_zst, p.response_zst, r.input_tokens "
    "FROM requests r JOIN payloads p ON p.request_id = r.id "
    "WHERE r.session_id = ? AND r.status = 'ok' AND p.redacted = 0 "
    "ORDER BY r.received_at DESC, r.id DESC LIMIT 1"
)


@dataclass(frozen=True)
class Ended:
    """A session that one model played alone, with the answer it ended with."""

    arm: str
    task: str
    solved: bool
    cost_usd: float
    steps: int
    request: CanonicalRequest
    answer: CanonicalResponse
    prompt_tokens: int


@dataclass(frozen=True)
class Rival:
    """How the model to beat did on one task."""

    solved: bool
    cost_usd: float
    steps: int


def parse_check(text: str) -> FinishCheckConfig:
    """A check written as model:rubric or model:rubric:effort."""
    model, _, rest = text.strip().partition(":")
    rubric, _, effort = rest.partition(":")
    fields = {"model": model, "rubric": rubric or "finish_v1", "effort": effort or None}
    return FinishCheckConfig.model_validate(fields)


def check_name(check: FinishCheckConfig) -> str:
    """A short name for a check, such as 'gpt-6-luna-v1-low'."""
    parts = [check.model.rsplit("/", 1)[-1], check.rubric.removeprefix("finish_"), check.effort]
    return "-".join(p for p in parts if p)


def read_ended(ledger: Path, folder: Path, arms: Collection[str]) -> list[Ended]:
    """Every session of the arms with the answer that ended it, or `ValueError` when one model
    did not play them all or the ledger no longer holds one."""
    manifest, rows = finished(folder)
    rows = [row for row in rows if row["arm"] in arms]
    if absent := sorted(set(arms) - {str(row["arm"]) for row in rows}):
        raise ValueError(f"{folder} has no session of {', '.join(absent)}")
    models = sorted({str(m) for row in rows for m in row["models"] if m})
    if len(models) != 1:
        raise ValueError(f"the arms used {', '.join(models)}, so no one model ended them all")
    found: list[Ended] = []
    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for row in rows:
            session = session_of(str(manifest["run_id"]), row)
            last = conn.execute(LAST_ANSWER, (session,)).fetchone()
            if last is None or last[1] is None:
                raise ValueError(f"the ledger no longer holds the end of session {session}")
            answer = CanonicalResponse.model_validate(decompress(last[1]))
            if answer.message.tool_calls:
                raise ValueError(f"session {session} did not end with an answer of its model")
            found.append(
                Ended(
                    arm=str(row["arm"]),
                    task=str(row["task"]),
                    solved=bool(row["passed"]),
                    cost_usd=float(row["cost_usd"]),
                    steps=int(row["steps"]),
                    request=CanonicalRequest.model_validate(decompress(last[0])),
                    answer=answer,
                    prompt_tokens=int(last[2] or 0),
                )
            )
    return found


def read_rival(folder: Path) -> tuple[str, dict[str, Rival]]:
    """The model to beat of a run and how it did on each task it played."""
    summary = json.loads((folder / "summary.json").read_text())
    beat = summary["metrics"].get("to_beat")
    if beat is None:
        raise ValueError(f"{folder} names no model to beat")
    _, rows = finished(folder)
    return str(beat["model"]), {
        str(row["task"]): Rival(bool(row["passed"]), float(row["cost_usd"]), int(row["steps"]))
        for row in rows
        if row["arm"] == beat["arm"]
    }


async def ask(
    gw: Gateway,
    guard: SpendGuard | None,
    check: FinishCheckConfig,
    sessions: Sequence[Ended],
    passes: int,
) -> list[dict[str, Any]]:
    """What a check says of each session's last answer, asked `passes` times."""
    entry = gw.catalog.get(check.model)
    targets = targets_for(gw, check.model)
    if entry is None or not targets:
        raise ValueError(f"{check.model} is not an enabled model")
    slots = asyncio.Semaphore(AT_ONCE)

    async def one(session: Ended, turn: int) -> dict[str, Any]:
        async with slots:
            ctx = RunCtx(
                gw=gw,
                req=session.request,
                app=gw.app_settings(EVAL_APP),
                deadline=Deadline.after(gw.clock, TIMEOUT_S),
                rng=request_rng(f"{session.request.request_id}:{turn}", gw.config.seed),
                prompt_tokens=0,
            )
            held = None
            if guard is not None:
                text = finish_prompt(session.request, session.answer.message.text(), check.rubric)
                most = check.max_output_tokens
                tokens = len(text) // 3 + 64
                held = guard.reserve(
                    worst_case_nusd(entry, input_tokens=tokens, max_output_tokens=most)
                )
            began = gw.clock.monotonic()
            verdict = await check_finish(ctx, check, targets, session.answer)
            if guard is not None and held is not None:
                # A call that failed may still have been billed, so it counts as its worst case.
                guard.settle(held, held.nusd if verdict.failed else verdict.cost_nusd)
            if verdict.failed and verdict.refused is None:
                raise RuntimeError(f"{check.model} could not be asked: {verdict.why}")
            usage = ctx.attempts[-1].usage if ctx.attempts else None
            return {
                "check": check_name(check),
                "arm": session.arm,
                "task": session.task,
                "pass": turn,
                "solved": session.solved,
                "done": verdict.done,
                "why": verdict.why,
                "refused": verdict.refused,
                "cost_usd": verdict.cost_nusd / 1e9,
                "input_tokens": usage.input_tokens if usage else 0,
                "output_tokens": usage.output_tokens if usage else 0,
                "seconds": gw.clock.monotonic() - began,
                "reply": verdict.reply,
            }

    return list(await asyncio.gather(*(one(s, k) for k in range(passes) for s in sessions)))


def rest_usd(session: Ended, rival: Rival, entry: CatalogEntry) -> float:
    """What the model to beat would still cost on a session it takes over, which is reading the
    conversation for the first time and the steps of its own that were not yet made."""
    reading = api_cost(entry, input_tokens=session.prompt_tokens).total_nusd / 1e9
    left = max(LEAST_STEPS, rival.steps - session.steps)
    return reading + left * rival.cost_usd / rival.steps


def tally(
    rows: Sequence[Mapping[str, Any]],
    sessions: Sequence[Ended],
    rivals: Mapping[str, Rival],
    entry: CatalogEntry,
) -> dict[str, Any]:
    """How many failed sessions a check catches and solved ones it flags, on average over its
    passes, and what the sessions would then solve at best and cost, beside the model to beat."""
    of = {(s.arm, s.task): s for s in sessions}
    passes = 1 + max(int(r["pass"]) for r in rows)
    moved = [r for r in rows if r["done"] is False]

    def counts(arm: str | None) -> dict[str, Any]:
        mine = [s for s in sessions if arm in (None, s.arm)]
        hit = [r for r in moved if arm in (None, r["arm"])]
        return {
            "sessions": len(mine),
            "failed": sum(not s.solved for s in mine),
            "caught": sum(not r["solved"] for r in hit) / passes,
            "solved": sum(s.solved for s in mine),
            "flagged": sum(bool(r["solved"]) for r in hit) / passes,
        }

    own = sum(s.cost_usd for s in sessions)
    asked = sum(float(r["cost_usd"]) for r in rows) / passes
    taken = [of[(str(r["arm"]), str(r["task"]))] for r in moved]
    rest = sum(rest_usd(s, rivals[s.task], entry) for s in taken) / passes
    most = sum(rivals[s.task].cost_usd for s in taken) / passes
    n = len(sessions)
    total = counts(None)
    return {
        **total,
        "no_verdict": sum(r["done"] is None for r in rows) / passes,
        "arms": [{"arm": arm, **counts(arm)} for arm in sorted({s.arm for s in sessions})],
        "check_cost_usd": asked / n,
        "check_seconds": sum(float(r["seconds"]) for r in rows) / len(rows),
        "solved_at_best": total["solved"] + total["caught"],
        "cost_per_task_usd": (own + asked + rest) / n,
        # Had the model to beat needed as much for the rest as for the whole of the task.
        "cost_at_most_usd": (own + asked + most) / n,
    }


def beside(sessions: Sequence[Ended], rivals: Mapping[str, Rival]) -> dict[str, Any]:
    """What the model to beat solved and cost on the same sessions' tasks, and the bar it sets."""
    theirs = [rivals[s.task] for s in sessions]
    solved = sum(r.solved for r in theirs)
    return {
        "solved": solved,
        "bar": solved - SHORT * len(sessions),
        "cost_per_task_usd": sum(r.cost_usd for r in theirs) / len(theirs),
    }


def best(found: Sequence[dict[str, Any]], rival_usd: float) -> dict[str, Any]:
    """The check with which the most sessions would be solved at best, among those that still
    cost less a task than the model to beat, and the cheaper of two that do equally well. When
    none costs less, the one that catches the most is confirmed all the same."""
    cheaper = [c for c in found if c["cost_per_task_usd"] < rival_usd]
    return max(cheaper or found, key=lambda c: (c["solved_at_best"], -c["cost_per_task_usd"]))


async def run_finish(
    config: SwitchyardConfig,
    catalog: Catalog,
    folder: Path,
    *,
    arms: Sequence[str],
    checks: Sequence[FinishCheckConfig],
    choose: Collection[str],
    confirm: Collection[str],
    passes: int = PASSES,
    max_usd: float = 1.0,
    env: Mapping[str, str] | None = None,
    root: Path = Path("results"),
) -> dict[str, Any]:
    ledger = sqlite_path(config.storage.db_url)
    if ledger is None or not ledger.exists():
        raise ValueError("the config names no ledger file, so the sessions cannot be read")
    if shared := set(choose) & set(confirm):
        raise ValueError(f"{len(shared)} tasks are both chosen on and confirmed on")
    ended = read_ended(ledger, folder, arms)
    rival, rivals = read_rival(folder)
    entry = catalog.get(rival)
    if entry is None:
        raise ValueError(f"{rival} has no catalog entry")
    halves = {
        "choose": [s for s in ended if s.task in choose],
        "confirm": [s for s in ended if s.task in confirm],
    }
    for name, sessions in halves.items():
        if not sessions or any(s.task not in rivals for s in sessions):
            raise ValueError(f"the run has too few sessions to {name} a check on")
    models = sorted({c.model for c in checks})
    settings = {
        # `captured` tells `make reproduce` that this reads traffic only this machine has.
        "captured": folder.name,
        "arms": ", ".join(arms),
        "checks": ", ".join(check_name(c) for c in checks),
        "passes": str(passes),
        "max_usd": str(max_usd),
    }
    if any_paid(config, models):
        settings["paid"] = "true"
    run = Run("finish", root=root, settings=settings)
    guard = None
    if any_real(config, models):
        cap = usd_to_nusd(Decimal(repr(max_usd)))
        guard = SpendGuard(dict(env or {}), run_cap_nusd=cap, run_id=run.run_id)
    gw = Gateway(config, catalog, env=dict(env or {}))
    await gw.start()
    try:
        compared: list[dict[str, Any]] = []
        for check in checks:
            rows = await ask(gw, guard, check, halves["choose"], passes)
            run.raw([{"half": "choose", **r} for r in rows])
            found = tally(rows, halves["choose"], rivals, entry)
            compared.append({"check": check_name(check), **check.model_dump(), **found})
        at_first = beside(halves["choose"], rivals)
        chosen = best(compared, at_first["cost_per_task_usd"])
        check = next(c for c in checks if check_name(c) == chosen["check"])
        rows = await ask(gw, guard, check, halves["confirm"], passes)
        run.raw([{"half": "confirm", **r} for r in rows])
    finally:
        await gw.stop()
    held = tally(rows, halves["confirm"], rivals, entry)
    then = beside(halves["confirm"], rivals)
    good = held["solved_at_best"] >= then["bar"]
    metrics: dict[str, Any] = {
        "run_id": folder.name,
        "model": halves["choose"][0].answer.model,
        "to_beat": rival,
        "passes": passes,
        "choose": {"tasks": len(choose), "to_beat": at_first, "checks": compared},
        "chosen": chosen["check"],
        "confirm": {"tasks": len(confirm), "to_beat": then, "check": held},
        "good_enough": good,
        "earned": good and held["cost_per_task_usd"] < then["cost_per_task_usd"],
        "spent_usd": guard.run_spent_nusd / 1e9 if guard is not None else 0.0,
    }
    status = "measured" if any_real(config, models) else "dry_run"
    summary = run.finish(status, metrics, environment_=environment())
    write_report(run.folder, summary)
    return summary
