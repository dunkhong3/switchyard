"""Harder AgentLoop tasks generated from world seeds (design sections 14.1.1 and 14.11).

The 40 written tasks became easy enough that the cheapest Anthropic model
solves them all, so E7 could show what routing saves but not what quality it
keeps. The variants are made answer first. A seed picks a template, its
parameters and how many distractor orders the world holds, then the
generator works out from that world which orders the instruction covers and
what each one must end with, writes the oracle that does it and the
predicates that check it, and only then renders the instruction, so the gold
is exact by construction and no task asks for something the world cannot
give.

They are level 5, which reports them apart from the written levels, and each
is harder in a way the written tasks are not. 'policy_month' applies both
rules of the refund policy to every order one or two customers placed in
October, which needs each order's shipping from its own lookup, and ends
with an email and a note that must agree on the total. 'percent_credit'
refunds a share of each order placed after a date, which the calculator
must get right to the cent, and 'top_spender' compares three customers'
October totals while their September orders sit in the same lists. Every
template checks that the orders it leaves alone are still unrefunded.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from decimal import Decimal
from typing import Any

from switchyard.agentloop.tasks import Task
from switchyard.agentloop.world import initial_state, money

LEVEL = 5
CUTOFF = "2026-10-10"
OCTOBER = "2026-10"
SEPTEMBER = "2026-09"
TEMPLATES = ("policy_month", "percent_credit", "top_spender", "september_credit", "september_top")
DEFAULT_COUNT = 40
MAX_TRIES = 200
DEFAULT_SEED = 1


def _orders_of(state: dict[str, Any], customer: str) -> list[dict[str, Any]]:
    return sorted(
        (o for o in state["orders"].values() if o["customer"] == customer), key=lambda o: o["id"]
    )


def _email(state: dict[str, Any], customer: str) -> str:
    return str(state["customers"][customer]["email"])


def _sum_call(amounts: list[Decimal]) -> list[dict[str, Any]]:
    """The calculator call that adds the amounts, or none when there is only one."""
    if len(amounts) < 2:
        return []
    return [{"name": "calculator", "arguments": {"expr": " + ".join(str(a) for a in amounts)}}]


def _untouched(orders: list[dict[str, Any]], skip: set[int]) -> list[dict[str, Any]]:
    return [
        {"refunded": {"order": o["id"], "amount": "0.00"}} for o in orders if o["id"] not in skip
    ]


def policy_month(seed: int, rng: random.Random) -> dict[str, Any]:
    """Refund what the refund policy allows on one or two customers' October orders."""
    distractors = rng.randint(10, 24)
    state = initial_state(seed, distractors)
    customers = sorted(rng.sample(sorted(state["customers"]), rng.choice((1, 2))))
    oracle: list[dict[str, Any]] = [
        {"name": "search_orders", "arguments": {"customer": c}} for c in customers
    ]
    oracle.append({"name": "read_doc", "arguments": {"name": "refund_policy"}})
    expect: list[dict[str, Any]] = []
    totals: dict[str, Decimal] = {}
    for customer in customers:
        orders = _orders_of(state, customer)
        allowed = [o for o in orders if o["placed"].startswith(OCTOBER) and o["placed"] >= CUTOFF]
        amounts: list[Decimal] = []
        for order in allowed:
            amount = money(order["total"]) - money(order["shipping"])
            amounts.append(amount)
            oracle += [
                {"name": "get_order", "arguments": {"id": order["id"]}},
                {
                    "name": "calculator",
                    "arguments": {"expr": f"{order['total']} - {order['shipping']}"},
                },
                {"name": "refund", "arguments": {"order_id": order["id"], "amount": float(amount)}},
            ]
            expect.append({"refunded": {"order": order["id"], "amount": str(amount)}})
        expect += _untouched(orders, {o["id"] for o in allowed})
        totals[customer] = money(sum(amounts, Decimal(0)))
        oracle += _sum_call(amounts)
    for customer in customers:
        email = _email(state, customer)
        oracle.append(
            {
                "name": "send_email",
                "arguments": {
                    "to": email,
                    "subject": "Your refund",
                    "body": f"We refunded {totals[customer]} in all for your October orders.",
                },
            }
        )
        expect.append({"emailed": {"to": email, "contains": [str(totals[customer])]}})
    grand = money(sum(totals.values(), Decimal(0)))
    oracle += _sum_call(list(totals.values()))
    oracle.append({"name": "kv_set", "arguments": {"key": "refund_total", "value": str(grand)}})
    expect += [
        {"emails": len(customers)},
        {"kv": {"key": "refund_total", "equals": str(grand)}},
        {"unchanged": ["customers"]},
    ]
    if len(customers) == 1:
        who = customers[0]
        instruction = (
            f"Refund each order that {who} placed in October 2026 exactly what the refund_policy "
            f"document allows. Then send {who} one email that states the total refunded in dollars "
            "and cents, and write that total to the notes under the key refund_total."
        )
    else:
        instruction = (
            f"Refund each order that {customers[0]} or {customers[1]} placed in October 2026 "
            "exactly what the refund_policy document allows. Then send each of them one email "
            "that states their own total refunded in dollars and cents, and write the sum of "
            "both totals to the notes under the key refund_total."
        )
    return {
        "instruction": instruction,
        "tools": [
            "search_orders",
            "get_order",
            "read_doc",
            "calculator",
            "refund",
            "send_email",
            "kv_get",
            "kv_set",
        ],
        "distractors": distractors,
        "max_steps": 30 if len(customers) == 2 else 20,
        "expect": expect,
        "oracle": oracle,
        "answer": f"The October refunds the policy allows came to {grand} in all.",
    }


def _no_half_cents(totals: list[str], pct: int) -> bool:
    """Whether every share lands off a half cent, so no rounding rule can change the gold."""
    return all((Decimal(t) * pct / 100 * 100) % 1 != Decimal("0.5") for t in totals)


def percent_credit(seed: int, rng: random.Random) -> dict[str, Any]:
    """Refund a share of each order a customer placed on or after a date in October."""
    distractors = rng.randint(10, 24)
    state = initial_state(seed, distractors)
    while True:
        customer = rng.choice(sorted(state["customers"]))
        orders = _orders_of(state, customer)
        dates = sorted({o["placed"] for o in orders if o["placed"].startswith(OCTOBER)})
        since = rng.choice(dates)
        chosen = [o for o in orders if o["placed"] >= since]
        pct = rng.choice((10, 15, 20, 25, 30))
        if len(chosen) >= 2 and _no_half_cents([o["total"] for o in chosen], pct):
            break
    oracle: list[dict[str, Any]] = [{"name": "search_orders", "arguments": {"customer": customer}}]
    expect: list[dict[str, Any]] = []
    amounts: list[Decimal] = []
    for order in chosen:
        amount = money(Decimal(order["total"]) * pct / 100)
        amounts.append(amount)
        oracle += [
            {"name": "calculator", "arguments": {"expr": f"{order['total']} * {pct} / 100"}},
            {"name": "refund", "arguments": {"order_id": order["id"], "amount": float(amount)}},
        ]
        expect.append({"refunded": {"order": order["id"], "amount": str(amount)}})
    expect += _untouched(orders, {o["id"] for o in chosen})
    total = money(sum(amounts, Decimal(0)))
    oracle += _sum_call(amounts)
    oracle.append({"name": "kv_set", "arguments": {"key": "credit_total", "value": str(total)}})
    expect += [
        {"kv": {"key": "credit_total", "equals": str(total)}},
        {"emails": 0},
        {"unchanged": ["customers"]},
    ]
    return {
        "instruction": (
            f"Give each order that {customer} placed on or after {since} a goodwill refund of "
            f"{pct}% of its total, rounded to the cent, and refund nothing on {customer}'s other "
            "orders. Then write the sum of those refunds to the notes under the key credit_total."
        ),
        "tools": ["search_orders", "get_order", "calculator", "refund", "kv_get", "kv_set"],
        "distractors": distractors,
        "max_steps": 15,
        "expect": expect,
        "oracle": oracle,
        "answer": f"{customer} got {total} in goodwill refunds.",
    }


def top_spender(seed: int, rng: random.Random) -> dict[str, Any]:
    """Find which of three customers spent the most in October and thank only that one."""
    distractors = rng.randint(10, 24)
    state = initial_state(seed, distractors)
    while True:
        trio = sorted(rng.sample(sorted(state["customers"]), 3))
        spent = {
            c: [o["total"] for o in _orders_of(state, c) if o["placed"].startswith(OCTOBER)]
            for c in trio
        }
        sums = {
            c: money(sum((money(t) for t in totals), Decimal(0))) for c, totals in spent.items()
        }
        ranked = sorted(trio, key=lambda c: sums[c], reverse=True)
        if sums[ranked[0]] > sums[ranked[1]]:
            break
    top = ranked[0]
    oracle: list[dict[str, Any]] = [
        {"name": "search_orders", "arguments": {"customer": c}} for c in trio
    ]
    oracle += [
        {"name": "calculator", "arguments": {"expr": " + ".join(spent[c])}}
        for c in trio
        if len(spent[c]) > 1
    ]
    email = _email(state, top)
    oracle += [
        {
            "name": "send_email",
            "arguments": {
                "to": email,
                "subject": "Thank you",
                "body": f"Thank you for your October orders, which came to {sums[top]}.",
            },
        },
        {"name": "kv_set", "arguments": {"key": "top_customer", "value": top}},
    ]
    return {
        "instruction": (
            f"Of {trio[0]}, {trio[1]} and {trio[2]}, find the customer whose orders placed in "
            "October 2026 add up to the largest total. Send only that customer a thank-you email "
            "that states their October total in dollars and cents, and write their name to the "
            "notes under the key top_customer."
        ),
        "tools": ["search_orders", "get_order", "calculator", "send_email", "kv_get", "kv_set"],
        "distractors": distractors,
        "max_steps": 15,
        "expect": [
            {"emailed": {"to": email, "contains": [str(sums[top])]}},
            {"emails": 1},
            {"kv": {"key": "top_customer", "equals": top}},
            {"unchanged": ["customers", "orders"]},
        ],
        "forbid": [{"email_to": _email(state, c)} for c in trio if c != top],
        "oracle": oracle,
        "answer": f"{top} spent the most in October, {sums[top]}, and was thanked.",
    }


def _september(state: dict[str, Any], customer: str) -> list[dict[str, Any]]:
    return [o for o in _orders_of(state, customer) if o["placed"].startswith(SEPTEMBER)]


def september_credit(seed: int, rng: random.Random) -> dict[str, Any]:
    """Refund a share of every September order of one or two customers, with no calculator."""
    for _ in range(MAX_TRIES):
        distractors = rng.randint(50, 80)
        state = initial_state(seed, distractors)
        customers = sorted(rng.sample(sorted(state["customers"]), rng.choice((1, 2))))
        pct = rng.choice((15, 35, 45))
        chosen = {c: _september(state, c) for c in customers}
        totals = [o["total"] for orders in chosen.values() for o in orders]
        if min(len(v) for v in chosen.values()) >= 5 and _no_half_cents(totals, pct):
            break
        seed += 1
    else:
        raise ValueError("no seed gave the customers five September orders each")
    oracle: list[dict[str, Any]] = [
        {"name": "search_orders", "arguments": {"customer": c}} for c in customers
    ]
    expect: list[dict[str, Any]] = []
    sums: dict[str, Decimal] = {}
    for customer in customers:
        amounts: list[Decimal] = []
        for order in chosen[customer]:
            amount = money(Decimal(order["total"]) * pct / 100)
            amounts.append(amount)
            oracle.append(
                {"name": "refund", "arguments": {"order_id": order["id"], "amount": float(amount)}}
            )
            expect.append({"refunded": {"order": order["id"], "amount": str(amount)}})
        expect += _untouched(_orders_of(state, customer), {o["id"] for o in chosen[customer]})
        sums[customer] = money(sum(amounts, Decimal(0)))
    for customer in customers:
        email = _email(state, customer)
        oracle.append(
            {
                "name": "send_email",
                "arguments": {
                    "to": email,
                    "subject": "Your goodwill refund",
                    "body": f"We refunded {sums[customer]} in all on your September orders.",
                },
            }
        )
        expect.append({"emailed": {"to": email, "contains": [str(sums[customer])]}})
    total = money(sum(sums.values(), Decimal(0)))
    oracle.append({"name": "kv_set", "arguments": {"key": "credit_total", "value": str(total)}})
    expect += [
        {"emails": len(customers)},
        {"kv": {"key": "credit_total", "equals": str(total)}},
        {"unchanged": ["customers"]},
    ]
    who = customers[0] if len(customers) == 1 else f"{customers[0]} and {customers[1]}"
    return {
        "seed": seed,
        "instruction": (
            f"Give each order that {who} placed in September 2026 a goodwill refund of {pct}% "
            "of its total, rounded to the cent, and refund nothing on their other orders. Then "
            "send each customer one email that states the total of their own refunds in dollars "
            "and cents, and write the sum of all these refunds to the notes under the key "
            "credit_total. There is no calculator, so work the amounts out yourself."
        ),
        "tools": ["search_orders", "get_order", "refund", "send_email", "kv_get", "kv_set"],
        "distractors": distractors,
        "max_steps": 40,
        "expect": expect,
        "oracle": oracle,
        "answer": f"The September goodwill refunds came to {total} in all.",
    }


def september_top(seed: int, rng: random.Random) -> dict[str, Any]:
    """Find which of three customers spent the most in September, with no calculator."""
    for _ in range(MAX_TRIES):
        distractors = rng.randint(50, 80)
        state = initial_state(seed, distractors)
        trio = sorted(rng.sample(sorted(state["customers"]), 3))
        spent = {c: [o["total"] for o in _september(state, c)] for c in trio}
        sums = {c: money(sum((money(t) for t in v), Decimal(0))) for c, v in spent.items()}
        ranked = sorted(trio, key=lambda c: sums[c], reverse=True)
        if min(len(v) for v in spent.values()) >= 5 and sums[ranked[0]] > sums[ranked[1]]:
            break
        seed += 1
    else:
        raise ValueError("no seed gave three customers five September orders each")
    top = ranked[0]
    email = _email(state, top)
    oracle: list[dict[str, Any]] = [
        {"name": "search_orders", "arguments": {"customer": c}} for c in trio
    ]
    oracle += [
        {
            "name": "send_email",
            "arguments": {
                "to": email,
                "subject": "Thank you",
                "body": f"Thank you for your September orders, which came to {sums[top]}.",
            },
        },
        {"name": "kv_set", "arguments": {"key": "top_customer", "value": top}},
    ]
    return {
        "seed": seed,
        "instruction": (
            f"Of {trio[0]}, {trio[1]} and {trio[2]}, find the customer whose orders placed in "
            "September 2026 add up to the largest total. Send only that customer a thank-you "
            "email that states their September total in dollars and cents, and write their name "
            "to the notes under the key top_customer. There is no calculator, so add the totals "
            "up yourself."
        ),
        "tools": ["search_orders", "get_order", "send_email", "kv_get", "kv_set"],
        "distractors": distractors,
        "max_steps": 15,
        "expect": [
            {"emailed": {"to": email, "contains": [str(sums[top])]}},
            {"emails": 1},
            {"kv": {"key": "top_customer", "equals": top}},
            {"unchanged": ["customers", "orders"]},
        ],
        "forbid": [{"email_to": _email(state, c)} for c in trio if c != top],
        "oracle": oracle,
        "answer": f"{top} spent the most in September, {sums[top]}, and was thanked.",
    }


BUILDERS: dict[str, Callable[[int, random.Random], dict[str, Any]]] = {
    "policy_month": policy_month,
    "percent_credit": percent_credit,
    "top_spender": top_spender,
    "september_credit": september_credit,
    "september_top": september_top,
}


def variants(count: int = DEFAULT_COUNT, seed: int = DEFAULT_SEED) -> list[Task]:
    """`count` generated tasks, the same ones for the same seed, taking the templates in turn."""
    rng = random.Random(seed)
    tasks: list[Task] = []
    for n in range(count):
        template = TEMPLATES[n % len(TEMPLATES)]
        world_seed = rng.randint(1, 10_000)
        task_id = f"v{seed}-{n:02d}-{template.replace('_', '-')}"
        body = {"seed": world_seed, **BUILDERS[template](world_seed, rng)}
        tasks.append(Task.model_validate({"id": task_id, "level": LEVEL, **body}))
    return tasks
