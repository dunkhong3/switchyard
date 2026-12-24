"""Which tasks of a stopped run of E7 count in the run that carries it on (ADR 0040)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from switchyard.bench import resume

ARMS: dict[str, dict[str, Any]] = {
    "escalation": {"model": "switchyard/auto", "policy": "economy"},
    "always_cheap": {"model": "fake/small", "policy": None},
}
TASKS = ["t1", "t2", "t3", "t4"]


def stopped_run(tmp_path: Path, **changes: Any) -> Path:
    """A run of four tasks whose first arm finished three and whose second finished them all."""
    folder = tmp_path / "e7" / "early"
    folder.mkdir(parents=True)
    manifest = {
        "experiment": "e7",
        "run_id": "early",
        "git": {"sha": "0123456789abcdef", "dirty": False},
        "settings": {"arms": str(ARMS), "tasks": "4"},
        **changes,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest))
    rows = [{"arm": "escalation", "task": t, "passed": t != "t3"} for t in TASKS[:3]]
    rows += [{"arm": "always_cheap", "task": t, "passed": False} for t in TASKS]
    rows.append({"arm": "always_cheap", "captured": "lha", "session": "s-1"})
    (folder / "raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return folder


@pytest.fixture(autouse=True)
def same_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(resume, "loop_unchanged", lambda commit: True)


def test_an_arm_that_stopped_plays_its_last_finished_task_again(tmp_path: Path) -> None:
    earlier = resume.load(stopped_run(tmp_path), ARMS)
    assert [r["task"] for r in earlier.kept("escalation", TASKS)] == ["t1", "t2"]
    assert [r["task"] for r in earlier.kept("always_cheap", TASKS)] == TASKS
    assert [r["task"] for r in earlier.kept("always_cheap", ["t2", "t9"])] == ["t2"]
    assert earlier.kept("cascade", TASKS) == []
    assert all(r["from_run"] == "early" for r in earlier.kept("always_cheap", TASKS))
    two = earlier.note("escalation", earlier.kept("escalation", TASKS), played=2, whole=False)
    assert "counts 2 tasks that run early finished at commit 0123456, and played every" in two
    one = earlier.note("always_cheap", earlier.kept("always_cheap", ["t1"]), played=3, whole=False)
    assert "counts 1 task that run early finished" in one


def test_a_setting_added_since_a_run_changes_an_arm_only_when_it_is_on(tmp_path: Path) -> None:
    # Regression: the finish check gave the escalation settings a field that is off by default,
    # and every paid run made before it would have been refused as run with other settings.
    were = {"escalation": {"policy": "economy", "app": {"escalation": {"tool_errors": 1}}}}
    settings = {"arms": str(were), "tasks": "4"}
    folder = stopped_run(tmp_path, settings=settings)

    def now(**added: Any) -> dict[str, dict[str, Any]]:
        escalation = {"tool_errors": 1, **added}
        return {"escalation": {"policy": "economy", "app": {"escalation": escalation}}}

    assert len(resume.load(folder, now(finish_check=None)).rows["escalation"]) == 3
    with pytest.raises(ValueError, match="ran escalation with other settings"):
        resume.load(folder, now(finish_check={"model": "fake/small"}))
    # A setting that the run did have still counts, also when it was on then and is off now.
    with pytest.raises(ValueError, match="ran escalation with other settings"):
        resume.load(folder, now(tool_errors=None))


def test_an_arm_that_is_only_kept_counts_every_task_it_finished(tmp_path: Path) -> None:
    earlier = resume.load(stopped_run(tmp_path), ARMS)
    kept = earlier.kept("escalation", TASKS, whole=True)
    assert [r["task"] for r in kept] == ["t1", "t2", "t3"]
    note = earlier.note("escalation", kept, played=0, whole=True)
    assert note == (
        "The arm escalation counts 3 tasks that run early finished at commit 0123456, "
        "and this run bought it no more."
    )
    done = earlier.kept("always_cheap", TASKS)
    assert earlier.note("always_cheap", done, played=0, whole=False).endswith(
        "and played none itself."
    )


def test_the_rule_looks_at_where_an_arm_stopped_and_never_at_how_a_task_went(
    tmp_path: Path,
) -> None:
    folder = stopped_run(tmp_path)
    rows = [json.loads(line) for line in (folder / "raw.jsonl").read_text().splitlines()]
    kept = []
    for passed in (True, False):
        flipped = [{**r, "passed": passed} for r in rows]
        (folder / "raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in flipped))
        kept.append([r["task"] for r in resume.load(folder, ARMS).kept("escalation", TASKS)])
    assert kept[0] == kept[1] == ["t1", "t2"]


def test_a_task_that_an_outage_ended_is_played_again_and_not_counted_as_failed(
    tmp_path: Path,
) -> None:
    # Regression: a run whose computer lost its network wrote every task left down as failed.
    folder = stopped_run(tmp_path)

    def ended(task: str, status: int) -> dict[str, Any]:
        why = [f"the gateway answered {status}"]
        return {
            "arm": "always_cheap",
            "task": task,
            "passed": False,
            "stopped": "error",
            "failures": why,
        }

    rows = [
        {"arm": "always_cheap", "task": "t1", "passed": True, "stopped": "answer", "failures": []},
        # A window too small for the request is the model's own limit, so it stays a failure.
        ended("t2", 400),
        ended("t3", 504),
        ended("t4", 422),
        {"arm": "escalation", "task": "t1", "stopped": "error", "failures": ["x"]},
    ]
    (folder / "raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    earlier = resume.load(folder, ARMS)
    # The last one it did finish is played again as well, as for any arm that stopped.
    assert [r["task"] for r in earlier.kept("always_cheap", TASKS)] == ["t1"]
    assert [r["task"] for r in earlier.kept("always_cheap", TASKS, whole=True)] == ["t1", "t2"]
    assert earlier.cut_note(ARMS) == [
        "Run early wrote down tasks whose sessions ended because the gateway reached no model, "
        "2 of the arm always_cheap, which count nowhere and were played again."
    ]
    assert earlier.cut_note(["escalation"]) == []
    both = resume.Earlier("early", "0123456", 4, {}, cut={"a": 1, "b": 2, "c": 3})
    assert "1 of the arm a, 2 of the arm b and 3 of the arm c, which" in both.cut_note("abc")[0]


def test_a_task_kept_twice_names_the_run_that_played_it(tmp_path: Path) -> None:
    folder = stopped_run(tmp_path)
    rows = [
        {"arm": "escalation", "task": "t1", "from_run": "first"},
        {"arm": "escalation", "task": "t2"},
    ]
    (folder / "raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    kept = resume.load(folder, ARMS).kept("escalation", TASKS)
    assert [(r["task"], r["from_run"]) for r in kept] == [("t1", "first")]
    # Each run a task came from is named with its commit, however many runs ago that was.
    earlier = resume.load(
        stopped_run(
            tmp_path / "later",
            settings={"arms": str(ARMS), "tasks": "4", "resumed": "first at abcdef0"},
        ),
        ARMS,
    )
    assert earlier.described() == "early at 0123456, first at abcdef0"
    mixed = [{"from_run": "first"}, {"from_run": "first"}, {"from_run": "early"}]
    assert earlier.runs(mixed) == {
        "early": {"commit": "0123456", "tasks": 1},
        "first": {"commit": "abcdef0", "tasks": 2},
    }
    # An arm that stopped before it played a task of its own has nothing of its own to repeat.
    (folder / "raw.jsonl").write_text(json.dumps(rows[0]) + "\n")
    kept = resume.load(folder, ARMS).kept("escalation", TASKS)
    assert [(r["task"], r["from_run"]) for r in kept] == [("t1", "first")]


@pytest.mark.parametrize(
    ("changes", "why"),
    [
        ({"experiment": "e6"}, "is a run of e6, not of e7"),
        ({"git": {"sha": "0123456", "dirty": True}}, "uncommitted changes"),
        ({"git": {"sha": None, "dirty": None}}, "uncommitted changes"),
        (
            {"settings": {"arms": str({"escalation": {"policy": "balanced"}}), "tasks": "4"}},
            "ran escalation with other settings",
        ),
    ],
)
def test_a_run_that_would_not_have_played_the_same_way_is_refused(
    tmp_path: Path, changes: dict[str, Any], why: str
) -> None:
    with pytest.raises(ValueError, match=why):
        resume.load(stopped_run(tmp_path, **changes), ARMS)


def test_a_run_without_a_manifest_or_from_another_agentloop_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = stopped_run(tmp_path)
    monkeypatch.setattr(resume, "loop_unchanged", lambda commit: False)
    with pytest.raises(ValueError, match="AgentLoop has changed"):
        resume.load(folder, ARMS)
    (folder / "manifest.json").unlink()
    with pytest.raises(ValueError, match="no manifest"):
        resume.load(folder, ARMS)


def test_the_loop_is_compared_with_the_commit_a_run_was_made_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.undo()
    monkeypatch.chdir(tmp_path)
    loop = tmp_path / resume.LOOP / "hard.py"
    loop.parent.mkdir(parents=True)
    loop.write_text("first\n")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.test"]
    for argv in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "commit.gpgsign=false", "commit", "-q", "--no-verify", "-m", "x"],
    ):
        subprocess.run([*git, *argv], check=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    commit = head.stdout.strip()
    (tmp_path / "elsewhere.py").write_text("a change outside AgentLoop\n")
    assert resume.loop_unchanged(commit)
    loop.write_text("second\n")
    assert not resume.loop_unchanged(commit)
    assert not resume.loop_unchanged("0" * 40)
