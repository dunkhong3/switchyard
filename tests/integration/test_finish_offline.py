"""Finish checks asked about the sessions of a run of E7 on fakes, whose verdicts are planted (M33)."""

from __future__ import annotations

import json
from collections import Counter
from itertools import count
from pathlib import Path
from typing import Any

import pytest

from support.gateway import fake_config
from switchyard.agentloop.hard import hard_tasks
from switchyard.bench.agents import run_e7
from switchyard.bench.finish import (
    Rival,
    best,
    check_name,
    parse_check,
    read_ended,
    rest_usd,
    run_finish,
)
from switchyard.bench.publish import finish_block
from switchyard.core.config import SwitchyardConfig
from switchyard.core.errors import InvalidUpstreamRequest, UpstreamError, UpstreamServerError
from switchyard.core.finishing import finish_prompt, finished
from switchyard.cost.catalog import load_catalog
from switchyard.execution.attempts import run_plan
from switchyard.telemetry.ledger.db import sqlite_path

FIRST = {t.id for t in hard_tasks(4, 2001, 1)}
OTHERS = {t.id for t in hard_tasks(4, 2005, 1)}


async def played(tmp_path: Path) -> tuple[SwitchyardConfig, Path]:
    """A run of E7 on eight tasks, half of which the cheap fake solved, as the test decides."""
    config = fake_config(tmp_path, overrides={"apps": {"eval": {"loop_guard": False}}})
    summary = await run_e7(
        config,
        load_catalog(config.catalog),
        hard_tasks(8, 2001, 1),
        root=tmp_path / "results",
        cheap="fake/small",
        order=["always_cheap", "fake/large"],
    )
    folder = tmp_path / "results" / "e7" / summary["run_id"]
    rows = [json.loads(line) for line in (folder / "raw.jsonl").read_text().splitlines()]
    for n, row in enumerate(rows):
        row["passed"] = row["arm"] != "always_cheap" or n % 2 == 0
    (folder / "raw.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert summary["metrics"]["to_beat"]["arm"] == "fake/large"
    return config, folder


async def test_checks_are_chosen_on_some_tasks_and_confirmed_on_others(tmp_path: Path) -> None:
    config, folder = await played(tmp_path)
    catalog = load_catalog(config.catalog)
    checks = [parse_check(c) for c in ("fake/large:finish_v1", "fake/small:finish_v2:low")]
    summary = await run_finish(
        config,
        catalog,
        folder,
        arms=["always_cheap"],
        checks=checks,
        choose=FIRST,
        confirm=OTHERS,
        passes=2,
        root=tmp_path / "results",
    )
    m = summary["metrics"]
    assert (summary["status"], m["to_beat"], m["spent_usd"]) == ("dry_run", "fake/large", 0.0)
    raw = tmp_path / "results" / "finish" / summary["run_id"] / "raw.jsonl"
    rows = [json.loads(line) for line in raw.open()]
    # Every check sees the first tasks, and only the chosen one sees the others.
    seen = Counter((r["half"], r["check"]) for r in rows)
    names = [check_name(c) for c in checks]
    assert names == ["large-v1", "small-v2-low"]
    assert seen == {("choose", names[0]): 8, ("choose", names[1]): 8, ("confirm", m["chosen"]): 8}
    assert {r["task"] for r in rows if r["half"] == "confirm"} == OTHERS
    for half, name, found in (
        *(("choose", c["check"], c) for c in m["choose"]["checks"]),
        ("confirm", m["chosen"], m["confirm"]["check"]),
    ):
        mine = [r for r in rows if (r["half"], r["check"]) == (half, name)]
        moved = [r for r in mine if r["done"] is False]
        assert (found["sessions"], found["failed"], found["solved"]) == (4, 2, 2)
        assert found["caught"] == sum(not r["solved"] for r in moved) / 2
        assert found["flagged"] == sum(r["solved"] for r in moved) / 2
        assert found["solved_at_best"] == 2 + found["caught"]
        assert found["arms"] == [
            {"arm": "always_cheap", **{k: found[k] for k in found["arms"][0] if k != "arm"}}
        ]
    assert m["choose"]["to_beat"]["bar"] == pytest.approx(4 - 0.05 * 4)
    with pytest.raises(ValueError, match="4 tasks are both chosen on and confirmed on"):
        await run_finish(
            config,
            catalog,
            folder,
            arms=["always_cheap"],
            checks=checks,
            choose=FIRST,
            confirm=FIRST,
        )


@pytest.mark.parametrize("error", [InvalidUpstreamRequest, UpstreamServerError])
async def test_a_refused_check_gives_no_verdict_but_an_outage_stops_the_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[UpstreamError]
) -> None:
    config, folder = await played(tmp_path)
    turn = count()

    async def first_fails(*args: Any) -> Any:
        if next(turn) == 0:
            raise error("upstream said no", backend_id="fake-api", status=400)
        return await run_plan(*args)

    monkeypatch.setattr("switchyard.execution.finish.run_plan", first_fails)
    asked = run_finish(
        config,
        load_catalog(config.catalog),
        folder,
        arms=["always_cheap"],
        checks=[parse_check("fake/large:finish_v1")],
        choose=FIRST,
        confirm=OTHERS,
        passes=2,
        root=tmp_path / "results",
    )
    if error is UpstreamServerError:
        with pytest.raises(RuntimeError, match="fake/large could not be asked"):
            await asked
        return
    # In front of a client the answer would have gone out unchecked, so that is what is counted.
    summary = await asked
    raw = tmp_path / "results" / "finish" / summary["run_id"] / "raw.jsonl"
    rows = [json.loads(line) for line in raw.open()]
    assert [(r["done"], r["refused"]) for r in rows if r["refused"]] == [(None, "upstream said no")]
    assert summary["metrics"]["choose"]["checks"][0]["no_verdict"] == 0.5


async def test_the_sessions_must_be_one_model_s_and_still_in_the_ledger(tmp_path: Path) -> None:
    config, folder = await played(tmp_path)
    ledger = sqlite_path(config.storage.db_url)
    assert ledger is not None
    (session, *_) = read_ended(ledger, folder, ["always_cheap"])
    assert session.request.tools
    assert not session.answer.message.tool_calls
    with pytest.raises(ValueError, match="so no one model ended them all"):
        read_ended(ledger, folder, ["always_cheap", "fake/large"])
    with pytest.raises(ValueError, match="has no session of cascade"):
        read_ended(ledger, folder, ["cascade"])
    empty = fake_config(tmp_path / "empty")
    other = sqlite_path(empty.storage.db_url)
    assert other is not None
    # What the model that takes over still costs is one reading and the steps not yet made.
    entry = load_catalog(config.catalog).get("anthropic/claude-haiku-5-5")
    assert entry is not None
    reading = rest_usd(session, Rival(True, 0.0, 10), entry)
    assert reading > 0
    per_step = rest_usd(session, Rival(True, 1.0, session.steps + 5), entry) - reading
    assert per_step == pytest.approx(5 / (session.steps + 5))
    assert rest_usd(session, Rival(True, 1.0, 1), entry) == pytest.approx(reading + 2.0)


def test_the_check_that_solves_the_most_for_less_is_chosen() -> None:
    def found(check: str, solved: float, cost: float) -> dict[str, Any]:
        return {"check": check, "solved_at_best": solved, "cost_per_task_usd": cost}

    checks = [found("a", 19.5, 0.015), found("b", 19.0, 0.012), found("c", 12.0, 0.008)]
    assert best(checks, 0.0169)["check"] == "a"
    # One that costs as much as the model to beat could never win, however much it catches.
    assert best(checks, 0.015)["check"] == "b"
    assert best([*checks, found("d", 19.5, 0.011)], 0.0169)["check"] == "d"
    assert best(checks, 0.001)["check"] == "a"


def test_a_check_is_named_and_its_reply_read_without_guessing() -> None:
    check = parse_check("openai/gpt-6-luna:finish_v2:low")
    assert (check.model, check.rubric, check.effort) == ("openai/gpt-6-luna", "finish_v2", "low")
    assert check_name(parse_check("a/b")) == "b-v1"
    with pytest.raises(ValueError, match="rubric"):
        parse_check("a/b:finish_v9")
    assert finished("Refund 3001 is missing.\n[[UNFINISHED]]") is False
    assert finished("[[unfinished]] at first, but then [[done]]") is True
    assert finished("I think it is done.") is None


async def test_a_prompt_shows_the_work_and_the_answer(tmp_path: Path) -> None:
    config, folder = await played(tmp_path)
    ledger = sqlite_path(config.storage.db_url)
    assert ledger is not None
    (session, *_) = read_ended(ledger, folder, ["always_cheap"])
    for version in ("finish_v1", "finish_v2"):
        shown = finish_prompt(session.request, "All five returns are handled.", version)
        assert "All five returns are handled." in shown
        assert session.request.tools[0].name in shown
        assert "Result of " in shown
        # The check may use nothing that only AgentLoop knows, such as its grader's failures.
        assert session.task not in shown
    with pytest.raises(ValueError, match="unknown finish rubric"):
        finish_prompt(session.request, "x", "rubric_v3")


def test_the_results_page_says_whether_a_live_run_was_earned(tmp_path: Path) -> None:
    counts = {"sessions": 20, "failed": 11, "caught": 8.5, "solved": 9, "flagged": 1.0}
    held = {
        **counts,
        "check_cost_usd": 0.001,
        "solved_at_best": 17.5,
        "cost_per_task_usd": 0.012,
    }
    metrics = {
        "run_id": "r1",
        "model": "a/cheap",
        "to_beat": "b/mid",
        "passes": 2,
        "chosen": "luna-v1",
        "earned": False,
        "choose": {
            "tasks": 20,
            "to_beat": {"solved": 20, "cost_per_task_usd": 0.0169},
            "checks": [{"check": "luna-v1", **held}, {"check": "luna-v2", **held}],
        },
        "confirm": {
            "tasks": 20,
            "to_beat": {"solved": 19, "cost_per_task_usd": 0.0169},
            "check": held,
        },
    }
    summary = {
        "experiment": "finish",
        "run_id": "r2",
        "git_sha": "0123456789",
        "status": "measured",
        "metrics": metrics,
    }
    block = "\n".join(finish_block(summary))
    assert "caught 8.5 of the 11 failed sessions" in block
    assert "flagged 1 of the 9 solved ones" in block
    assert "`b/mid` alone solved 19 for 1.69, so it cannot match that model for less" in block
    assert "| luna-v2 | to choose on | 8.5 of 11 | 1 of 9 | 0.100 | 17.5 of 20 | 1.20 |" in block
    assert "| `b/mid` alone | to confirm on | - | - | - | 19 of 20 | 1.69 |" in block
    earned = {**summary, "metrics": {**metrics, "earned": True}}
    assert "so a live run was earned." in "\n".join(finish_block(earned))
