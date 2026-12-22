"""Whether the signs of trouble mark the failed sessions, read from a run of E7 on fakes (M28)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from support.gateway import fake_config
from switchyard.agentloop.hard import hard_tasks
from switchyard.bench.agents import run_e7
from switchyard.bench.publish import readme_block
from switchyard.bench.signs import SIGNS, run_signs
from switchyard.core.config import SwitchyardConfig
from switchyard.cost.catalog import load_catalog

CAPTURING = {
    "capture": True,
    # Low enough that 'economy' starts each session on the small fake.
    "quality_floor": 0.3,
    "loop_guard": False,
    "cache": {"exact": False, "semantic": False},
    "limits": {"rpm": None, "tpm": None, "concurrent": None},
}


async def played(tmp_path: Path) -> tuple[SwitchyardConfig, Path]:
    """A run of E7 whose always-cheap arm solved the first of its three tasks and no other."""
    config = fake_config(tmp_path, overrides={"apps": {"eval": CAPTURING}})
    summary = await run_e7(
        config,
        load_catalog(config.catalog),
        hard_tasks(3, 2001, 5),
        root=tmp_path / "results",
        cheap="fake/small",
        escalate="fake/large",
        escalation={"tool_errors": 1},
        order=["escalation", "always_cheap"],
    )
    folder = tmp_path / "results" / "e7" / summary["run_id"]
    rows = [json.loads(line) for line in (folder / "raw.jsonl").read_text().splitlines()]
    # Whether a fake solves a task is a matter of its planted skill, so the test decides it.
    for n, row in enumerate(r for r in rows if r["arm"] == "always_cheap"):
        row["passed"] = n == 0
    (folder / "raw.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return config, folder


def rows_of(folder: Path, arm: str) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in (folder / "raw.jsonl").read_text().splitlines()]
    return [r for r in rows if r["arm"] == arm]


async def test_each_sign_is_counted_at_a_session_s_last_request(tmp_path: Path) -> None:
    config, folder = await played(tmp_path)
    summary = run_signs(config, folder, root=tmp_path / "results")
    found = summary["metrics"]
    assert (found["sessions"], found["solved"], found["failed"]) == (3, 1, 2)
    assert (found["arm"], found["model"]) == ("always_cheap", "fake/small")
    assert list(found["signs"]) == list(SIGNS)
    # A session's last request holds the answers to every step but the one it asks for.
    first, *others = (r["steps"] - 1 for r in rows_of(folder, "always_cheap"))
    assert found["signs"]["steps"]["solved_mean"] == first
    assert found["signs"]["steps"]["failed_mean"] == pytest.approx(sum(others) / 2)
    more = sum((n > first) + 0.5 * (n == first) for n in others) / 2
    assert found["signs"]["steps"]["failed_shows_more"]["value"] == pytest.approx(more)
    # The hard tier plants timeouts, and one error is all this run's thresholds asked for.
    assert found["signs"]["tool_errors"]["failed_mean"] >= 1
    assert found["would_move"] == {"solved": 1, "failed": 2}
    # A run on fakes stays a dry run, so the results page never shows it as measured.
    assert summary["status"] == "dry_run"
    manifest = json.loads(
        (tmp_path / "results" / "signs" / summary["run_id"] / "manifest.json").read_text()
    )
    assert manifest["settings"]["captured"] == folder.name


async def test_the_results_page_tables_the_signs_of_a_measured_run(tmp_path: Path) -> None:
    config, folder = await played(tmp_path)
    summary = run_signs(config, folder, root=tmp_path / "results")
    docs = tmp_path / "docs"
    (docs / "signs").mkdir(parents=True)
    page = docs / "signs" / "summary.json"
    page.write_text(json.dumps({**summary, "status": "measured"}))
    text = readme_block(docs)
    assert "would have moved 1 of the 1 solved sessions and 2 of the 2 failed ones" in text
    assert all(f"| {sign} | " in text for sign in SIGNS)
    page.write_text(json.dumps(summary))
    assert "would have moved" not in readme_block(docs)


async def test_sessions_that_cannot_answer_the_question_are_refused(tmp_path: Path) -> None:
    config, folder = await played(tmp_path)
    with pytest.raises(ValueError, match="used 2 models"):
        run_signs(config, folder, arm="escalation", root=tmp_path / "results")
    raw = (folder / "raw.jsonl").read_text()
    (folder / "raw.jsonl").write_text(raw.replace('"passed": true', '"passed": false'))
    with pytest.raises(ValueError, match="both solved and failed"):
        run_signs(config, folder, root=tmp_path / "results")
    # A session that the ledger has dropped would leave a hole that the counts do not show.
    (folder / "raw.jsonl").write_text(raw.replace("hard-d5-s2003", "hard-d5-s2999"))
    with pytest.raises(ValueError, match="no longer holds 1 of"):
        run_signs(config, folder, root=tmp_path / "results")
    manifest = folder / "manifest.json"
    manifest.write_text(manifest.read_text().replace('"dry_run"', '"unfinished"'))
    with pytest.raises(ValueError, match="not a finished run of e7"):
        run_signs(config, folder, root=tmp_path / "results")
