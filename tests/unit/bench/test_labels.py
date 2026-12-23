from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from switchyard.agentloop.hard import hard_tasks
from switchyard.agentloop.tasks import Task
from switchyard.agentloop.variants import variants
from switchyard.bench.facts import flatten
from switchyard.bench.labels import RULES, Replay, read_results, rule_name, run_labels
from switchyard.bench.publish import labels_block, report_markdown
from switchyard.core.config import PriorConfig
from switchyard.cost.catalog import load_catalog
from switchyard.routing.predictors.prior import ruled_prior

CATALOG = load_catalog("catalog/models.yaml")
CHEAP, STRONG = "anthropic/claude-haiku-5-5", "anthropic/claude-sonnet-5-5"
KNOWN, NEW = variants(40, 1), hard_tasks(8, 2001, 5)


def _results(folder: Path) -> Path:
    """Results in which the strong model solves everything and the cheap one all but the new role,
    whose failures stop early, as the real ones do."""
    folder.mkdir()
    for model, cost in ((CHEAP, 0.001), (STRONG, 0.04)):

        def row(task: Task, model: str = model, cost: float = cost) -> dict[str, Any]:
            passed = model == STRONG or task in KNOWN or task is NEW[0]
            return {
                "task": task.id,
                "passed": passed,
                "steps": 9 if passed else 2,
                "cost_usd": cost,
            }

        for name, tasks in (("known", KNOWN), ("new", NEW)):
            body = {"model": model, "policy": None, "results": [row(t) for t in tasks]}
            (folder / f"{model.replace('/', '-')}-{name}.json").write_text(json.dumps(body))
    # An arm that a router played says nothing about one model alone, so it is left out.
    routed = {"model": CHEAP, "policy": "economy", "results": [{"task": KNOWN[0].id}]}
    (folder / "routed.json").write_text(json.dumps(routed))
    return folder


def test_the_replay_shows_that_a_new_role_needs_its_own_record(tmp_path: Path) -> None:
    folder = _results(tmp_path / "in")
    summary = run_labels(CATALOG, folder, [CHEAP, STRONG], KNOWN, NEW, draws=12, root=tmp_path)
    assert summary["status"] == "simulated"
    m = summary["metrics"]
    assert (m["tasks"], m["known_roles"], m["new_tasks"]) == (48, 5, 8)
    # One solved session of nine steps beside seven failures of two reads better by request.
    assert m["models"][CHEAP]["new_role_by_session"] == pytest.approx(1 / 8)
    assert m["models"][CHEAP]["new_role_by_request"] == pytest.approx(9 / 23)
    assert m["models"][STRONG]["solved"] == 1.0
    rules = {r["rule"]: r for r in m["rules"]}
    released, now = rules[rule_name(RULES[0])], rules[m["now"]]
    assert released["family_min"] == 20
    # With nothing seen of the new role both trust the easy work, and one session is enough for
    # the rule that the router has now, while the released one keeps sending the role there.
    for rule in (released, now):
        assert rule["new_role"]["floor_85"]["after_0"]["solved"] < 0.2
    assert now["new_role"]["floor_85"]["after_1"]["solved"] > 0.8
    assert released["new_role"]["floor_85"]["after_1"]["solved"] < 0.2
    assert m["now"] == rule_name(PriorConfig())
    half = now["halves"]["floor_75"]
    assert half["solved"] == 1.0
    assert half["cost_per_task_usd"] == pytest.approx((20 * 0.001 + 4 * 0.04) / 24)


def test_the_tables_name_each_rule_and_mark_the_one_the_router_uses(tmp_path: Path) -> None:
    folder = _results(tmp_path / "in")
    summary = run_labels(CATALOG, folder, [CHEAP, STRONG], KNOWN, NEW, draws=3, root=tmp_path)
    block = "\n".join(labels_block(summary))
    assert "Claude Haiku 5.5 alone solved 85.4% for 0.10 cents a task" in block
    # One table for the halves and one for the new role, each with a row a rule and a floor.
    rows = [line for line in block.splitlines() if line.startswith("| 0.")]
    assert len(rows) == 2 * 2 * len(RULES)
    marked = [r for r in rows if "as the router does" in r]
    assert len(marked) == 4
    assert all(r[7:].startswith("| session | 1 | the role's own record") for r in marked)
    assert rows[0].startswith("| 0.75 | request | 20 | the whole task | ")
    assert "| 0 | 1 | 2 | 3 | 4 | 6 |" in block
    assert rows[0] in report_markdown(summary)
    found: dict[str, Any] = {}
    flatten(summary["metrics"], "labels", found)
    assert found["labels.rules.session-1-own.halves.floor_75.solved"] == 1.0


def test_the_same_seed_gives_the_same_replay(tmp_path: Path) -> None:
    folder = _results(tmp_path / "in")
    again = [
        run_labels(CATALOG, folder, [CHEAP, STRONG], KNOWN, NEW, draws=3, root=tmp_path / str(n))[
            "metrics"
        ]
        for n in range(2)
    ]
    assert again[0] == again[1]


def test_a_replay_needs_every_task_played_alone_and_one_new_role(tmp_path: Path) -> None:
    folder = _results(tmp_path / "in")
    with pytest.raises(ValueError, match="no result of openai/gpt-6-luna alone for 48"):
        read_results(folder, ["openai/gpt-6-luna"], [*KNOWN, *NEW])
    results = read_results(folder, [CHEAP, STRONG], [*KNOWN, *NEW])
    with pytest.raises(ValueError, match="one role that no known task has"):
        Replay(CATALOG, results, KNOWN[:20], KNOWN[20:])


def test_models_with_the_same_prices_are_told_apart_by_their_record(tmp_path: Path) -> None:
    folder = _results(tmp_path / "in")
    results = read_results(folder, [CHEAP, STRONG], [*KNOWN, *NEW])
    same = {CHEAP: results[CHEAP], "openai/gpt-6-luna": results[STRONG]}
    replay = Replay(CATALOG, same, KNOWN, NEW)
    prior = ruled_prior(replay.entries, PriorConfig())
    replay.teach(prior, replay.new, [t.id for t in NEW])
    assert replay.choose(prior, replay.new, 0.75) == "openai/gpt-6-luna"
