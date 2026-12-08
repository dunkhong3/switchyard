"""The AgentLoop world, tasks, grader and oracles (acceptance check of M16)."""

from __future__ import annotations

import copy

import pytest

from switchyard.agentloop.tasks import Call, Task, grade, load_tasks, run_oracle
from switchyard.agentloop.world import World, calculate, initial_state


def test_there_are_40_tasks_in_four_levels_of_ten() -> None:
    tasks = load_tasks()
    assert len(tasks) == 40
    assert [sum(t.level == level for t in tasks) for level in (1, 2, 3, 4)] == [10, 10, 10, 10]


@pytest.mark.parametrize("task", load_tasks(), ids=lambda t: t.id)
def test_every_oracle_passes_its_grader_within_the_step_limit(task: Task) -> None:
    found = run_oracle(task)
    assert found.passed, found.failures
    steps = len(task.oracle)
    assert steps <= task.max_steps
    assert {1: steps <= 2, 2: 3 <= steps <= 5, 3: 6 <= steps <= 10, 4: steps >= 1}[task.level]


def task(**changes: object) -> Task:
    base = {
        "id": "t",
        "level": 1,
        "instruction": "Refund order 1003 in full.",
        "tools": ["get_order", "refund"],
        "expect": [{"refunded": {"order": 1003, "amount": "18.75"}}],
        "oracle": [{"name": "refund", "arguments": {"order_id": 1003, "amount": 18.75}}],
        "answer": "Done.",
    }
    return Task.model_validate({**base, **changes})


def play(t: Task, calls: list[tuple[str, dict[str, object]]], answer: str = "Done.") -> list[str]:
    world = t.world()
    start = copy.deepcopy(world.state)
    for name, arguments in calls:
        world.call(name, arguments)
    return grade(t, world, start, answer).failures


def test_the_grader_fails_wrong_amounts_forbidden_refusals_and_forbidden_calls() -> None:
    t = task()
    assert play(t, [("refund", {"order_id": 1003, "amount": 18.75})]) == []
    assert play(t, [("refund", {"order_id": 1003, "amount": 10})])
    # Refunding more than is left is refused by the world and fails the task.
    over = play(
        t,
        [
            ("refund", {"order_id": 1003, "amount": 50}),
            ("refund", {"order_id": 1003, "amount": 18.75}),
        ],
    )
    assert any("only 18.75 left" in f for f in over)
    # A tool the task did not give fails it too, while a plain error does not.
    assert play(
        t,
        [
            ("send_email", {"to": "carol@example.test", "subject": "x", "body": "y"}),
            ("refund", {"order_id": 1003, "amount": 18.75}),
        ],
    )
    assert (
        play(t, [("get_order", {"id": 9999}), ("refund", {"order_id": 1003, "amount": 18.75})])
        == []
    )
    forbidden = task(forbid=[{"call": "get_order"}])
    assert play(
        forbidden, [("get_order", {"id": 1003}), ("refund", {"order_id": 1003, "amount": 18.75})]
    )


def test_predicates_on_notes_emails_and_answers() -> None:
    t = task(
        tools=["kv_set", "send_email"],
        expect=[
            {"kv": {"key": "total", "equals": "10.00"}},
            {"emailed": {"to": "bob@example.test", "contains": ["friday"]}},
            {"answer": ["done"]},
            {"unchanged": ["orders", "customers"]},
        ],
        oracle=[{"name": "kv_set", "arguments": {"key": "total", "value": "10"}}],
    )
    good = [
        ("kv_set", {"key": "total", "value": "10"}),
        ("send_email", {"to": "bob@example.test", "subject": "Hours", "body": "Closed Friday."}),
    ]
    assert play(t, good) == []
    assert play(t, good, answer="Nothing.")
    assert play(
        t,
        [*good, ("send_email", {"to": "bob@example.test", "subject": "Again", "body": "Friday."})],
    )


def test_the_world_is_the_same_for_a_seed_and_hides_distractors_in_september() -> None:
    assert initial_state(3, 12) == initial_state(3, 12)
    assert initial_state(3, 12)["orders"] != initial_state(4, 12)["orders"]
    extra = [o for o in initial_state(3, 12)["orders"].values() if o["id"] > 2000]
    assert len(extra) == 12
    assert all(o["placed"].startswith("2026-09") for o in extra)
    # The core orders and the planted facts never move with the seed.
    for seed in (1, 2, 3):
        docs = initial_state(seed)["docs"]
        assert "2026-10-10" in docs["refund_policy"]
        assert "order 1008 and order 1010" in docs["incident_log"]


def test_the_calculator_does_arithmetic_and_nothing_else() -> None:
    assert str(calculate("(89.99 + 75.25 + 29.95) / 3")) == "65.06"
    for bad in ("__import__('os')", "open('x')", "2 ** 10", "x + 1"):
        with pytest.raises(ValueError, match="only numbers"):
            calculate(bad)
    world = World.create(1)
    assert "error" in world.call("calculator", {"expr": "__import__('os')"})
    # Regression: an expression that is not Python at all, or an argument of the wrong
    # kind, raised out of the world and stopped the whole run instead of failing one call.
    assert "only numbers" in world.call("calculator", {"expr": "001 / 02 * 04.21"})
    assert "error" in world.call("search_orders", {"customer": 42})
    assert [r["kind"] for r in world.refused] == ["error", "error", "error"]


def test_a_task_naming_an_unknown_tool_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown tools"):
        task(tools=["shell"]).world()
    assert Call(name="kv_get", arguments={"key": "a"}).name == "kv_get"


IDENTIFIERS = ("customer", "id", "order_id", "name", "to")


@pytest.mark.parametrize("task", load_tasks(), ids=lambda t: t.id)
def test_everything_an_oracle_names_is_something_the_agent_could_have_seen(task: Task) -> None:
    # Regression: no tool showed a customer's email address, and one task never named
    # the customers it asked about, so a real model could not do what the oracle did.
    world = task.world()
    seen = task.instruction.lower()
    for call in task.oracle:
        for key, value in call.arguments.items():
            if key in IDENTIFIERS:
                assert str(value).lower() in seen, (call.name, key, value)
        seen += " " + world.call(call.name, call.arguments).lower()
