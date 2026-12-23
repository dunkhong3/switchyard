"""AgentLoop's level 5, the harder tasks generated from world seeds (design section 14.11)."""

from __future__ import annotations

import copy
from collections import Counter

import pytest
import typer

from switchyard.agentloop.tasks import Task, grade, run_oracle
from switchyard.agentloop.variants import TEMPLATES, variants
from switchyard.cli.agentloop_cmds import select

VARIANTS = variants()
IDENTIFIERS = ("customer", "id", "order_id", "name", "to")


def test_the_variants_are_the_same_for_a_seed_and_take_every_template() -> None:
    assert [t.model_dump() for t in variants(9, 4)] == [t.model_dump() for t in variants(9, 4)]
    assert [t.instruction for t in variants(9, 4)] != [t.instruction for t in variants(9, 5)]
    assert len({t.id for t in VARIANTS}) == len(VARIANTS) == 40
    assert {t.level for t in VARIANTS} == {5}
    kinds = Counter(next(k for k in TEMPLATES if k.replace("_", "-") in t.id) for t in VARIANTS)
    assert kinds == dict.fromkeys(TEMPLATES, 8)
    assert [t.id for t in select([], "variants:6:3")] == [t.id for t in variants(6, 3)]
    assert len(select([], "variants")) == 40
    both = select([], "variants:2:12+hard:2:2101:5")
    assert [t.level for t in both] == [5, 5, 6, 6]
    with pytest.raises(typer.BadParameter, match="twice"):
        select([], "variants:2:12+variants:1:12")
    # The September templates leave the calculator out, so the agent adds up the cents itself.
    assert all("calculator" not in t.tools for t in VARIANTS if "september" in t.id)


@pytest.mark.parametrize("task", VARIANTS, ids=lambda t: t.id)
def test_every_variant_oracle_passes_its_grader_within_the_step_limit(task: Task) -> None:
    found = run_oracle(task)
    assert found.passed, found.failures
    assert 5 <= len(task.oracle) <= task.max_steps


@pytest.mark.parametrize("task", VARIANTS, ids=lambda t: t.id)
def test_everything_a_variant_oracle_names_is_something_the_agent_could_have_seen(
    task: Task,
) -> None:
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


def test_a_variant_fails_a_refund_it_did_not_ask_for_and_an_email_to_the_wrong_customer() -> None:
    policy = next(t for t in VARIANTS if "policy-month" in t.id)
    world = policy.world()
    refunded = {r["refunded"]["order"] for r in policy.expect if "refunded" in r}
    customer = next(o["customer"] for o in world.state["orders"].values() if o["id"] in refunded)
    # Every order of the customer the policy refunds nothing on must stay unrefunded.
    untouched = next(
        o["id"]
        for o in world.state["orders"].values()
        if o["customer"] == customer
        and {"refunded": {"order": o["id"], "amount": "0.00"}} in policy.expect
    )
    assert _played_with(policy, ("refund", {"order_id": untouched, "amount": 1}))
    top = next(t for t in VARIANTS if "top-spender" in t.id)
    other = next(rule["email_to"] for rule in top.forbid)
    assert _played_with(top, ("send_email", {"to": other, "subject": "Hi", "body": "Thanks"}))
