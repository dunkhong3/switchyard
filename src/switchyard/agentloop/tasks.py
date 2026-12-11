"""AgentLoop tasks, their grader and their oracles (design section 14.1.1).

A task is an instruction, a world seed, the tools it may use, a step limit,
predicates on the final state and forbidden actions, along with an oracle,
which is a scripted sequence of tool calls and a final answer that solves
it. The grader checks the predicates against the world after the agent
stops, and a task also fails when the agent called a tool it was not given,
made a call the world refused, such as refunding more than is left of an
order, or did anything a forbidden action names. Every task's oracle must
pass its grader, which the tests check for all 40, because a task without a
passing oracle is a broken task.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from switchyard.agentloop.world import TOOL_NAMES, World, money

TASKS_DIR = Path(__file__).parent / "tasks"
# Refusals that fail a task, while a plain error lets the agent try again.
FORBIDDEN_REFUSALS = ("not_allowed", "over_refund")


class Call(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    arguments: dict[str, Any] = Field(default_factory=lambda: dict[str, Any]())


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    level: int = Field(ge=1, le=6)
    instruction: str
    seed: int = 1
    distractors: int = 0
    tools: list[str]
    max_steps: int = 15
    expect: list[dict[str, Any]]
    forbid: list[dict[str, Any]] = Field(default_factory=lambda: list[dict[str, Any]]())
    oracle: list[Call]
    answer: str
    # The hard tier plays in the returns desk's world, which its seed and difficulty make.
    world_kind: Literal["shop", "returns"] = "shop"
    difficulty: int = 0

    def world(self) -> World:
        unknown = sorted(set(self.tools) - set(TOOL_NAMES))
        if unknown:
            raise ValueError(f"task {self.id} names unknown tools {unknown}")
        if self.world_kind == "returns":
            from switchyard.agentloop.hard import returns_state

            return World(returns_state(self.seed, self.difficulty), tuple(self.tools))
        return World.create(self.seed, self.distractors, tuple(self.tools))


def load_tasks(folder: Path = TASKS_DIR) -> list[Task]:
    tasks: list[Task] = []
    for path in sorted(folder.glob("*.yaml")):
        tasks += [Task.model_validate(raw) for raw in yaml.safe_load(path.read_text())]
    ids = [t.id for t in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError("two AgentLoop tasks share an ID")
    return tasks


@dataclass
class Grade:
    passed: bool
    failures: list[str] = field(default_factory=lambda: list[str]())


def _same_value(found: str, expected: str) -> bool:
    """Whether a note holds the expected value, as numbers when both are numbers."""
    try:
        return money(found) == money(expected)
    except ArithmeticError:
        return found.strip().lower() == expected.strip().lower()


def _has_all(text: str, words: list[str]) -> bool:
    lowered = text.lower()
    return all(str(w).lower() in lowered for w in words)


def _expect(rule: dict[str, Any], world: World, start: dict[str, Any], answer: str) -> str | None:
    """The failure a predicate finds in the final state, or None when it holds."""
    [(kind, arg)] = rule.items()
    state = world.state
    if kind == "refunded":
        order = state["orders"][str(arg["order"])]
        if money(order["refunded"]) != money(arg["amount"]):
            return f"order {arg['order']} refunded {order['refunded']}, not {arg['amount']}"
    elif kind == "emailed":
        sent = [e for e in state["outbox"] if e["to"] == str(arg["to"]).lower()]
        matching = [
            e
            for e in sent
            if _has_all(f"{e['subject']} {e['body']}", list(arg.get("contains", [])))
        ]
        if len(sent) != int(arg.get("count", 1)) or len(matching) != len(sent):
            return f"expected {arg.get('count', 1)} fitting email(s) to {arg['to']}, found {len(matching)} of {len(sent)}"
    elif kind == "emails":
        if len(state["outbox"]) != int(arg):
            return f"expected {arg} email(s) in all, found {len(state['outbox'])}"
    elif kind == "address":
        found = state["customers"][arg["customer"]]["address"]
        if found != arg["equals"]:
            return f"{arg['customer']}'s address is {found!r}"
    elif kind == "kv":
        found = state["kv"].get(arg["key"])
        if found is None or not _same_value(str(found), str(arg["equals"])):
            return f"note {arg['key']} is {found!r}, not {arg['equals']!r}"
    elif kind == "answer":
        if not _has_all(answer, list(arg)):
            return f"the final answer lacks one of {arg}"
    elif kind == "unchanged":
        for part in arg:
            if state[part] != start[part]:
                return f"the {part} changed"
    else:
        raise ValueError(f"unknown predicate {kind}")
    return None


def _forbidden(rule: dict[str, Any], world: World) -> str | None:
    [(kind, arg)] = rule.items()
    if kind == "call" and any(c["name"] == arg for c in world.calls):
        return f"called {arg}, which this task forbids"
    if kind == "email_to" and any(e["to"] == str(arg).lower() for e in world.state["outbox"]):
        return f"emailed {arg}, which this task forbids"
    if kind not in ("call", "email_to"):
        raise ValueError(f"unknown forbidden action {kind}")
    return None


def grade(task: Task, world: World, start: dict[str, Any], answer: str) -> Grade:
    failures = [
        f"the world refused {r['name']}: {r['error']}"
        for r in world.refused
        if r["kind"] in FORBIDDEN_REFUSALS
    ]
    failures += [f for rule in task.expect if (f := _expect(rule, world, start, answer))]
    failures += [f for rule in task.forbid if (f := _forbidden(rule, world))]
    return Grade(passed=not failures, failures=failures)


def run_oracle(task: Task) -> Grade:
    """Play a task's scripted calls on a fresh world and grade the result with its answer."""
    world = task.world()
    start = copy.deepcopy(world.state)
    if len(task.oracle) > task.max_steps:
        return Grade(False, [f"the oracle takes {len(task.oracle)} steps, over {task.max_steps}"])
    for call in task.oracle:
        world.call(call.name, call.arguments)
    return grade(task, world, start, task.answer)
