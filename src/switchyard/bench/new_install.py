"""A new install played live, beside the best single model on the same tasks (M35, ADR 0050).

`switchyard bench cold-start` chose from published results the rule by which a
new install serves its models and tries them, and this plays that start for
real. One gateway has the config of a new install with trials turned on, and
a ledger that is empty. It plays AgentLoop's tasks in one shuffled order, and
as soon as a task is graded every request of its session is labelled through
`POST /v1/feedback`, so whatever the router knows of a model beyond the
catalog's guess comes from sessions that it chose itself. The other gateway
can call one model and no other, has a ledger of its own, and plays the same
tasks in the same order at the same time, so both meet the providers at the
same hour of the day.

The result is how many tasks each solved and what they cost, learning
included, judged by the rule that the plan fixed before the first call,
with the cost of a task over each block of sessions, which is the learning
curve, and the models that served each role. A run that an outage ends is
carried on with `resume`, which copies its ledgers, so the router goes on
with what it had learned.

With `beside` the model alone is not played again, and its results are those
of an earlier run of the same tasks in the same order, so that a new rule can
be tested without paying for that model a second time (M41, ADR 0055).
"""

from __future__ import annotations

import asyncio
import functools
import json
import random
import shutil
import sqlite3
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

from switchyard.agentloop.tasks import Task
from switchyard.bench import resume as resuming
from switchyard.bench.agents import (
    APP,
    alone,
    any_paid,
    any_real,
    arm_row,
    paired,
    play_arm,
    stopped_note,
    with_app,
    write_task,
)
from switchyard.bench.cold_start import BLOCK, FEWER, HARD, SAVING, SINGLE, beats
from switchyard.bench.publish import write_report
from switchyard.bench.runs import Run, environment
from switchyard.core.config import SwitchyardConfig
from switchyard.core.config_load import resolve_app
from switchyard.cost.catalog import Catalog

EXPERIMENT = "new-install"
NEW = "new_install"
LEDGERS = "ledgers"
# The sessions in which the router tried a model that it would not have picked.
TRIED = (
    "SELECT DISTINCT r.session_id FROM requests r JOIN decisions d ON d.request_id = r.id "
    "WHERE d.explored = 1"
)


def role_of(task: Task) -> str:
    """The agent role a task is work of. Each template of the variants offers tools of its own,
    so each is a role, and the hard tier has one kind of task."""
    return "hard" if str(task.level) == HARD else task.id.split("-", 2)[2]


def _on_ledger(config: SwitchyardConfig, folder: Path, earlier: Path | None) -> SwitchyardConfig:
    """The config on a ledger in `folder`, which is empty unless it carries on an earlier one."""
    if earlier is not None:
        shutil.copytree(earlier, folder)
    folder.mkdir(parents=True, exist_ok=True)
    url = f"sqlite+aiosqlite:///{folder / 'ledger.db'}"
    storage = config.storage.model_copy(update={"db_url": url})
    return config.model_copy(update={"storage": storage})


def trials(folder: Path) -> set[str]:
    """The sessions of a ledger that the router gave to a model on trial."""
    ledger = (folder / "ledger.db").resolve()
    with closing(sqlite3.connect(f"{ledger.as_uri()}?mode=ro", uri=True)) as conn:
        return {str(session) for (session,) in conn.execute(TRIED)}


def served_by(row: Mapping[str, Any]) -> str:
    """The model that answered most steps of a session, which is all of them unless it fell back,
    from the model of every step or from how many steps each model answered."""
    steps = Counter[str](row["models"])
    del steps[""]
    return steps.most_common(1)[0][0] if steps else ""


def _part(rows: Sequence[Mapping[str, Any]], tried: Collection[str]) -> dict[str, Any]:
    """What some of an arm's sessions came to."""
    cost = sum(float(r["cost_usd"]) for r in rows)
    return {
        "tasks": len(rows),
        "passed": sum(bool(r["passed"]) for r in rows),
        "cost_usd": cost,
        "cost_per_session_usd": cost / len(rows) if rows else None,
        "tried": sum(r["session"] in tried for r in rows),
        "served_by": dict(sorted(Counter(served_by(r) for r in rows).items())),
    }


def learning(
    rows: Sequence[Mapping[str, Any]], roles: Mapping[str, str], tried: Collection[str], block: int
) -> dict[str, Any]:
    """An arm's sessions in the order it played them, by block and by role, with the model that
    served each role at the end, which is the last one that was not a trial."""
    by_role: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_role.setdefault(roles[str(row["task"])], []).append(row)
    found: list[dict[str, Any]] = []
    for role, group in sorted(by_role.items()):
        served = [served_by(r) for r in group if r["session"] not in tried]
        found.append(
            {"role": role, **_part(group, tried), "serves": served[-1] if served else None}
        )
    return {
        **_part(rows, tried),
        "curve": {
            f"to_{start + len(rows[start : start + block])}": _part(
                rows[start : start + block], tried
            )
            for start in range(0, len(rows), block)
        },
        "roles": found,
    }


def judge(
    new: Mapping[str, Any],
    single: Mapping[str, Any],
    tasks: int,
    *,
    saving: float = SAVING,
    fewer: int = FEWER,
) -> dict[str, Any] | None:
    """Whether the new install beat the single model, by the rule of the plan, which has nothing
    to say of a run in which either did not play every task."""
    if {new["tasks"], single["tasks"]} != {tasks}:
        return None
    failures = [int(row["tasks"]) - int(row["passed"]) for row in (new, single)]
    cost, other = float(new["cost_usd"]), float(single["cost_usd"])
    return {
        "saving": saving,
        "fewer": fewer,
        "saved": 1 - cost / other if other else None,
        "solved_fewer": failures[0] - failures[1],
        "won": other > 0
        and beats(cost, failures[0], other, failures[1], saving=saving, fewer=fewer),
    }


def rule_of(config: SwitchyardConfig) -> dict[str, Any]:
    """The settings by which an install serves its models and tries them, as a run records them."""
    app, serving, prior = resolve_app(config, APP), config.router.serving, config.router.prior
    return {
        "policy": app.policy,
        "floor": app.quality_floor,
        "proof": serving.proof,
        "start": serving.start,
        "below_reference": serving.below_reference,
        "reference_model": app.reference_model,
        "tries": app.exploration.epsilon,
        "max_failures": app.exploration.max_failures,
        "max_labels": prior.max_labels,
        "max_age_days": prior.max_age_days,
    }


def saved_in(folders: Sequence[Path]) -> dict[str, str]:
    """The runs that an arm's saved results are from, and the day, in UTC, the last of them ended."""
    found = [json.loads((folder / "manifest.json").read_text()) for folder in folders]
    return {
        "runs": " and ".join(str(m["run_id"]) for m in found),
        "played_on": max(str(m["finished_at"]) for m in found)[:10],
    }


def in_order(
    rows: Iterable[dict[str, Any]], wanted: Sequence[str], model: str
) -> list[dict[str, Any]]:
    """A model's saved results on these tasks, in their order, or `ValueError` when one lacks."""
    by_task = {str(r["task"]): r for r in rows}
    if lacking := [task for task in wanted if task not in by_task]:
        raise ValueError(f"{model} has no saved result for {len(lacking)} of the tasks")
    return [by_task[task] for task in wanted]


async def run_new_install(
    config: SwitchyardConfig,
    catalog: Catalog,
    tasks: Sequence[Task],
    *,
    single: str = SINGLE,
    seed: int = 0,
    block: int = BLOCK,
    max_usd: float = 5.0,
    root: Path = Path("results"),
    resume: Path | None = None,
    beside: Path | None = None,
) -> dict[str, Any]:
    """Play the tasks on a new install that learns as it goes and on one model alone, at once, or
    beside what that model did with them in the run whose folder `beside` names."""
    enabled = [b.id for b in config.models if b.enabled]
    if single not in enabled:
        raise ValueError(f"{single} is not an enabled model")
    if not tasks:
        raise ValueError("a new install needs tasks to learn from")
    order = random.Random(f"{seed}:order").sample(list(tasks), len(tasks))
    wanted = [t.id for t in order]
    started = with_app(config, {"explore": True})
    one, policy = alone(with_app(config, {}), single)
    rule = rule_of(started)
    arms: dict[str, dict[str, Any]] = {
        NEW: {"model": "switchyard/auto", "policy": None, "order": seed, "rule": rule},
        single: {"model": "switchyard/auto", "policy": policy, "order": seed, "alone": single},
    }
    earlier = resuming.load(resume, arms, EXPERIMENT) if resume is not None else None
    settings = {"arms": str(arms), "tasks": str(len(tasks)), "max_usd": str(max_usd)}
    saved: list[dict[str, Any]] = []
    if beside is not None:
        before = resuming.load(beside, {single: arms[single]}, EXPERIMENT)
        saved = in_order(before.kept(single, wanted, whole=True), wanted, single)
        settings["beside"] = before.described()
    if any_paid(config, enabled):
        settings["paid"] = "true"
    if earlier is not None:
        settings["resumed"] = earlier.described()
    run = Run(EXPERIMENT, root=root, settings=settings, seeds={"order": seed})

    stops: dict[str, str | None] = {}

    async def play(name: str, gateway: SwitchyardConfig) -> list[dict[str, Any]]:
        """One arm's rows in the order of its tasks, each with the session it was played in."""
        folder = run.folder / LEDGERS / name.replace("/", "_")
        before = None if resume is None else resume / LEDGERS / folder.name
        # All that it finished counts, since the router has learned from every one of them.
        kept = earlier.kept(name, wanted, whole=True) if earlier is not None else []
        run.raw(kept)
        done = {str(r["task"]) for r in kept}
        left = [t for t in order if t.id not in done]
        report: dict[str, Any] = {"metrics": {}, "results": []}
        if left:
            report = await play_arm(
                _on_ledger(gateway, folder, before),
                catalog,
                left,
                model=arms[name]["model"],
                policy=arms[name]["policy"],
                run_id=f"{run.run_id}-{name}",
                max_usd=max_usd,
                lease_usd=max_usd,
                keep=functools.partial(write_task, run, name),
                report=name == NEW,
            )
        elif before is not None:
            shutil.copytree(before, folder)
        rows = [{"arm": name, **r} for r in [*kept, *report["results"]]]
        rows.sort(key=lambda r: wanted.index(r["task"]))
        if kept:
            run.notes.append(
                f"The arm {name} counts {len(kept)} tasks that the run it carries on had finished, "
                "and its gateway went on with that run's ledger."
            )
        why = report["metrics"].get("stopped")
        run.notes += stopped_note(
            f"The arm {name}", {"metrics": {"stopped": why}, "results": rows}, len(order), "tasks"
        )
        stops[name] = why
        return [{**r, "session": resuming.session_of(run.run_id, r)} for r in rows]

    playing = {NEW: started} if saved else {NEW: started, single: one}
    results = await asyncio.gather(*(play(name, gateway) for name, gateway in playing.items()))
    played = dict(zip(playing, results, strict=True))
    if saved:
        alone_then = [{"arm": single, **r} for r in saved]
        run.raw(alone_then)
        played[single] = [{**r, "session": resuming.session_of("", r)} for r in alone_then]
    roles = {t.id: role_of(t) for t in order}
    rows: list[dict[str, Any]] = []
    for name, results in played.items():
        folder = run.folder / LEDGERS / name.replace("/", "_")
        rows.append(
            {
                **arm_row(name, results, stops.get(name)),
                **learning(results, roles, trials(folder) if name in playing else (), block),
            }
        )
    rows[0]["paired"] = paired(played, [single]).get(NEW, {})
    rows[1]["alone"] = single
    metrics: dict[str, Any] = {
        "tasks": len(order),
        "block": block,
        "rule": rule,
        "single": single,
        "arms": rows,
    }
    if (verdict := judge(rows[0], rows[1], len(order))) is not None:
        metrics["verdict"] = verdict
    if beside is not None:
        metrics["beside"] = about = saved_in([beside])
        run.notes.append(
            "The new install started from an empty ledger and was told how each session ended. "
            f"{single} was not played again, and its results are those of {about['runs']}, which "
            f"played the same tasks in the same order on {about['played_on']}."
        )
    else:
        run.notes.append(
            "Both gateways started from an empty ledger and played the tasks in the same order at "
            "the same time, and only the new install was told how each session ended."
        )
    status = "measured" if any_real(config, enabled) else "dry_run"
    if status == "dry_run":
        run.notes.append(
            "Every model here is a fake, so this checks the pipeline and measures nothing."
        )
    summary = run.finish(status, metrics, environment_=environment())
    write_report(run.folder, summary)
    return summary
