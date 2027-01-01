"""The verdict and the tables of a new install played live (M35, M41, ADRs 0050 and 0055)."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from switchyard.agentloop.hard import hard_tasks
from switchyard.agentloop.variants import TEMPLATES, variants
from switchyard.bench.new_install import NEW, in_order, judge, learning, role_of, served_by
from switchyard.bench.publish import new_install_block
from switchyard.bench.tau_bench import MAY_LOSE

SINGLE = "openai/gpt-6.1-terra"
CHEAP = "openai/gpt-6-luna"


def played(n: int, model: str, cost: float, failed: int = 0) -> list[dict[str, Any]]:
    """Sessions of one model over two roles, the first few of which fail."""
    return [
        {
            "task": f"t{i}",
            "session": f"s{i}",
            "passed": i >= failed,
            "cost_usd": cost,
            "models": [model, model],
        }
        for i in range(n)
    ]


def arm(name: str, rows: list[dict[str, Any]], tried: set[str]) -> dict[str, Any]:
    roles = {f"t{i}": ("hard" if i % 3 == 0 else "top-spender") for i in range(len(rows))}
    found = learning(rows, roles, tried, 50)
    rate = found["passed"] / found["tasks"]
    return {"arm": name, "success_rate": {"value": rate, "low": rate, "high": rate}, **found}


@pytest.mark.parametrize(
    ("cost", "passed", "won"),
    [(0.80, 289, True), (0.801, 289, False), (0.80, 288, False), (0.10, 299, True)],
)
def test_the_verdict_is_the_rule_of_the_plan(cost: float, passed: int, won: bool) -> None:
    single = {"tasks": 300, "passed": 299, "cost_usd": 1.0}
    found = judge({"tasks": 300, "passed": passed, "cost_usd": cost}, single, 300)
    assert found is not None
    assert found["won"] is won
    assert found["solved_fewer"] == 299 - passed
    assert found["saved"] == pytest.approx(1 - cost)


def test_a_run_that_did_not_play_every_task_has_no_verdict() -> None:
    whole = {"tasks": 300, "passed": 299, "cost_usd": 1.0}
    assert judge({**whole, "tasks": 299}, whole, 300) is None
    assert judge(whole, {**whole, "tasks": 299}, 300) is None


@pytest.mark.parametrize(
    ("cost", "passed", "won"), [(5.6, 106, True), (5.61, 106, False), (5.6, 105, False)]
)
def test_on_tau_bench_it_may_cost_as_much_and_lose_five_points(
    cost: float, passed: int, won: bool
) -> None:
    single = {"tasks": 150, "passed": 113, "cost_usd": 5.6}
    fewer = math.floor(MAY_LOSE * 150)
    new = {"tasks": 150, "passed": passed, "cost_usd": cost}
    found = judge(new, single, 150, saving=0.0, fewer=fewer)
    assert found is not None
    assert (found["won"], found["fewer"]) == (won, 7)


def test_a_session_is_served_by_the_model_of_most_steps() -> None:
    assert served_by({"models": [CHEAP, SINGLE, SINGLE, ""]}) == SINGLE
    assert served_by({"models": {CHEAP: 9, SINGLE: 2}}) == CHEAP
    assert served_by({"models": [""]}) == served_by({"models": {}}) == ""


def test_saved_results_stand_in_the_order_of_the_tasks_or_not_at_all() -> None:
    saved = [{"task": "b", "passed": True}, {"task": "a", "passed": False}, {"task": "c"}]
    assert [r["task"] for r in in_order(saved, ["a", "b"], SINGLE)] == ["a", "b"]
    with pytest.raises(ValueError, match="has no saved result for 2 of the tasks"):
        in_order(saved, ["a", "d", "e"], SINGLE)


def test_every_template_of_the_variants_is_a_role_and_the_hard_tier_one() -> None:
    easy = {role_of(t) for t in variants(40, 30)}
    assert easy == {name.replace("_", "-") for name in TEMPLATES}
    assert {role_of(t) for t in hard_tasks(5, 2301, 5)} == {"hard"}


def test_the_tables_are_the_same_from_a_saved_summary() -> None:
    # A saved summary sorts the names of a mapping, which would put 100 sessions before 50.
    rows = played(150, SINGLE, 0.01)
    for i in range(60, 150):
        rows[i] |= {"models": [CHEAP], "cost_usd": 0.001}
    new = arm(NEW, rows, {"s60", "s149"})
    alone = arm(SINGLE, played(150, SINGLE, 0.01, failed=1), set())
    metrics = {"tasks": 150, "block": 50, "single": SINGLE, "arms": [new, alone]}
    metrics["verdict"] = judge(new, alone, 150)
    summary = {
        "experiment": "new-install",
        "run_id": "r",
        "git_sha": "0123456789",
        "status": "measured",
        "metrics": metrics,
    }
    text = "\n".join(new_install_block(summary))
    assert text == "\n".join(new_install_block(json.loads(json.dumps(summary, sort_keys=True))))
    assert "| Sessions so far | 50 | 100 | 150 |" in text
    assert "| a new install, cents a task | 1.00 | 0.28 | 0.10 |" in text
    assert "| GPT-6.1 Terra alone, failed | 1 | 0 | 0 |" in text
    assert "| a new install, share of what GPT-6.1 Terra alone cost |" in text
    assert "The new install won by the rule of ADR 0050" in text
    assert "played 150 new tasks of AgentLoop" in text
    # The last session was a trial, so the model before it is the one that serves.
    assert new["roles"][1]["serves"] == CHEAP
    assert "GPT-6 Luna 60, GPT-6.1 Terra 40" in text
    # A run that did not play the single model again says whose results it stands beside.
    metrics["beside"] = {"runs": "earlier", "played_on": "2026-12-27"}
    text = "\n".join(new_install_block(summary, "new-install-default"))
    assert "kept in `docs/results/new-install-default/`" in text
    assert "played 150 tasks of AgentLoop" in text
    assert "what GPT-6.1 Terra alone did with the same tasks in run earlier on 2026-12-27." in text
    assert "The new install won by the rule of ADR 0055" in text
