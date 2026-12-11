"""AgentLoop's hard tier, a returns desk generated from world seeds (M22, ADR 0032)."""

from __future__ import annotations

import copy

import pytest

from switchyard.agentloop.hard import TOOLS, hard_task, hard_tasks, knobs
from switchyard.agentloop.tasks import Task, grade, run_oracle
from switchyard.cli.agentloop_cmds import select

IDENTIFIERS = ("customer", "id", "order_id", "name", "to")
TASKS = [task for d in range(1, 6) for task in hard_tasks(8, 1, d)]


def test_the_same_seed_gives_the_same_tasks_and_the_selector_takes_the_tier() -> None:
    assert [t.model_dump() for t in hard_tasks(3, 5, 4)] == [
        t.model_dump() for t in hard_tasks(3, 5, 4)
    ]
    assert hard_task(5, 4).expect != hard_task(6, 4).expect
    assert [t.id for t in select([], "hard:3:5:4")] == ["hard-d4-s5", "hard-d4-s6", "hard-d4-s7"]
    assert {t.level for t in TASKS} == {6}
    with pytest.raises(ValueError, match="difficulty"):
        knobs(6)


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_every_oracle_passes_its_grader_within_the_step_limit(task: Task) -> None:
    found = run_oracle(task)
    assert found.passed, found.failures
    assert len(task.oracle) <= task.max_steps
    # From the second difficulty on, a task needs between 15 and 40 tool calls.
    if task.difficulty >= 2:
        assert 15 <= len(task.oracle) <= 40


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_everything_an_oracle_names_is_something_the_agent_could_have_seen(task: Task) -> None:
    world = task.world()
    seen = task.instruction.lower()
    for call in task.oracle:
        for key, value in call.arguments.items():
            if key in IDENTIFIERS:
                assert str(value).lower() in seen, (call.name, key, value)
        seen += " " + world.call(call.name, call.arguments).lower()


def _played_with(task: Task, extra: tuple[str, dict[str, object]]) -> list[str]:
    world = task.world()
    start = copy.deepcopy(world.state)
    for call in task.oracle:
        world.call(call.name, call.arguments)
    world.call(*extra)
    return grade(task, world, start, task.answer).failures


def test_each_rule_of_the_policy_fails_a_task_that_breaks_it() -> None:
    task = hard_task(3, 5)
    world = task.world()
    first = world.state["returns"][0]
    customer = world.state["orders"][str(first["order_id"])]["customer"]
    assert _played_with(task, ("issue_store_credit", {"customer": customer, "amount": 5}))
    opted = next(rule["email_to"] for rule in task.forbid if "email_to" in rule)
    assert _played_with(task, ("send_email", {"to": opted, "subject": "Hi", "body": "Hello"}))
    declined = next(
        rule["refunded"]["order"]
        for rule in task.expect
        if "refunded" in rule
        and rule["refunded"]["amount"] == "0.00"
        and int(rule["refunded"]["order"]) >= 3001
    )
    assert _played_with(task, ("refund", {"order_id": declined, "amount": 1}))


def test_a_tracking_timeout_is_a_plain_error_the_agent_recovers_from() -> None:
    task = hard_task(2, 4)
    world = task.world()
    flaky = int(world.state["flaky"][0])
    first = world.call("get_shipment", {"order_id": flaky})
    assert "timed out" in first
    assert "timed out" not in world.call("get_shipment", {"order_id": flaky})
    assert [r["kind"] for r in world.refused] == ["error"]
    # The oracle itself asks again, so a timeout never fails a task on its own.
    assert run_oracle(task).passed


def test_the_tier_hides_its_facts_and_offers_tools_it_never_needs() -> None:
    task = hard_task(4, 4)
    assert "gold" not in task.instruction
    assert not any(str(n) in task.instruction for n in range(3001, 3010))
    used = {call.name for call in task.oracle}
    assert {"search_products", "issue_store_credit"} <= set(TOOLS) - used
    assert set(task.tools) == set(TOOLS)
    # The promotions matter only once an order was bought with one, from the fourth difficulty.
    assert "get_promotions" in used
    assert "get_promotions" not in {call.name for call in hard_task(4, 3).oracle}


def test_the_hardest_tasks_hold_every_kind_of_trap() -> None:
    world = hard_task(7, 5).world()
    statuses = [r["status"] for r in world.state["returns"]]
    assert statuses.count("closed") == 1
    assert any(o.get("promotion") for o in world.state["orders"].values())
    open_orders = [
        world.state["orders"][str(r["order_id"])]
        for r in world.state["returns"]
        if r["status"] == "open"
    ]
    assert sum(1 for o in open_orders if o["refunded"] != "0.00") == 2
