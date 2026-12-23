"""Carrying on a run of E7 that a budget or an interruption stopped (ADR 0040).

E7 on AgentLoop's hard tier costs real money, and when a budget runs out
partway, every task the run finished has been paid for. A later run that is
given the stopped run's folder counts those tasks and plays only the rest, so
the money buys new tasks rather than the same ones again. It counts them only
where it would have played them the same way, which means under an arm with
the same settings, on a tree without uncommitted changes, and with the same
AgentLoop, whose tasks, world, grader and loop must not have changed between
the two commits.

An arm that did not get through its tasks plays the last one it finished
again, whatever its outcome, because the little money left may have decided
which models could still answer it, as when a session that had moved to the
strong model fell back to a cheaper one once the strong one no longer fit.
The rule looks at where the arm stopped and never at how a task went, so it
cannot favour an arm. An arm that the new run only keeps plays nothing, so
all of its finished tasks count, as they did in the run that stopped.
"""

from __future__ import annotations

import ast
import json
import subprocess
from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

LOOP = "src/switchyard/agentloop"


@dataclass(frozen=True)
class Earlier:
    """A stopped run, with the tasks each of its arms finished, in the order it played them."""

    run_id: str
    commit: str
    tasks: int
    rows: dict[str, list[dict[str, Any]]]
    # The runs that this one had itself carried on, with the commit each was made at.
    before: dict[str, str] = field(default_factory=lambda: dict[str, str]())

    def kept(
        self, arm: str, wanted: Collection[str], *, whole: bool = False
    ) -> list[dict[str, Any]]:
        """The tasks of an arm that count in the new run, each naming the run that played it,
        which with `whole` are all it finished, because the new run plays nothing after them."""
        rows = self.rows.get(arm, [])
        # A task that this run had itself kept from an earlier one was already judged there.
        own = [r for r in rows if "from_run" not in r]
        if own and len(rows) < self.tasks and not whole:
            rows = [r for r in rows if r is not own[-1]]
        return [{"from_run": self.run_id, **r} for r in rows if r["task"] in wanted]

    def described(self) -> str:
        """This run and those it carried on, each at its commit, as a manifest records them."""
        return ", ".join(
            f"{run} at {commit}"
            for run, commit in {self.run_id: self.commit, **self.before}.items()
        )

    def runs(self, kept: Collection[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
        """How many of the kept tasks each run played, and the commit it was made at."""
        commits = {self.run_id: self.commit, **self.before}
        return {
            run: {"commit": commits.get(run), "tasks": tasks}
            for run, tasks in sorted(Counter(str(r["from_run"]) for r in kept).items())
        }

    def note(
        self, arm: str, kept: Collection[Mapping[str, Any]], *, played: int, whole: bool
    ) -> str:
        counts = " and ".join(
            f"{found['tasks']} {'task' if found['tasks'] == 1 else 'tasks'} that run {run} "
            f"finished at commit {found['commit']}"
            for run, found in self.runs(kept).items()
        )
        rest = (
            ", and this run bought it no more."
            if whole
            else ", and played none itself."
            if not played
            else ", and played every other task itself, among them the last one that run "
            f"{self.run_id} finished before it stopped."
        )
        return f"The arm {arm} counts {counts}{rest}"


def loop_unchanged(commit: str) -> bool:
    """Whether AgentLoop, with its tasks, world and grader, is what it was at a commit."""
    argv = ["git", "diff", "--quiet", commit, "--", LOOP]
    return subprocess.run(argv, capture_output=True, check=False).returncode == 0


def load(folder: Path, arms: Mapping[str, dict[str, Any]]) -> Earlier:
    """Read a stopped run, or raise `ValueError` when its tasks cannot count beside new ones."""
    path = folder / "manifest.json"
    if not path.exists():
        raise ValueError(f"{folder} has no manifest.json, so nothing says how its tasks ran")
    manifest: dict[str, Any] = json.loads(path.read_text())
    if manifest.get("experiment") != "e7":
        raise ValueError(f"{folder} is a run of {manifest.get('experiment')}, not of e7")
    git: dict[str, Any] = manifest.get("git") or {}
    if not git.get("sha") or git.get("dirty") is not False:
        raise ValueError(f"{folder} ran on a tree with uncommitted changes")
    settings: dict[str, Any] = manifest["settings"]
    were = cast(dict[str, Any], ast.literal_eval(str(settings["arms"])))
    changed = [name for name, arm in arms.items() if name in were and were[name] != arm]
    if changed:
        raise ValueError(f"{folder} ran {', '.join(changed)} with other settings")
    if not loop_unchanged(str(git["sha"])):
        raise ValueError(f"AgentLoop has changed since {folder} ran")
    rows: dict[str, list[dict[str, Any]]] = {}
    for line in (folder / "raw.jsonl").read_text().splitlines():
        row: dict[str, Any] = json.loads(line)
        if "captured" not in row:
            rows.setdefault(str(row["arm"]), []).append(row)
    before = dict(p.split(" at ") for p in str(settings.get("resumed", "")).split(", ") if p)
    return Earlier(
        str(manifest["run_id"]), str(git["sha"])[:7], int(settings["tasks"]), rows, before
    )
