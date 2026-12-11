"""AgentLoop's hard tier, a returns desk on which models differ (M22, ADR 0032).

The cheapest Anthropic model solved every written task and nearly every
variant, so the agent experiments could show what routing saves but not
whether it keeps quality. A hard task works through a queue of return
requests by a returns policy that sits in a document, so the agent has to
find every fact it needs across several tools, which are the queue, read a
page at a time, each order, each customer's tier and whether they opted out
of email, each shipment, whose tracking sometimes times out once, and the
shop's promotions. The policy declines a return requested more than thirty
days after delivery, refunds a lost shipment its total and shipping, refunds
a defective item its total, and charges a standard customer who changed
their mind a restocking fee of a tenth, while an order bought with a
promotion is refunded from what was paid and an order already partly
refunded gets only the rest. The agent must refund each order exactly,
email each customer who has not opted out about their order, skip the
requests that are closed, leave the store credit tool alone, save the
total in a note and report it, while the tools for products and store
credit are there to distract.

Tasks are made answer first, as the variants are. A world seed and a
difficulty make the world, the policy works out from it what every order
must end with, and only then are the oracle, the predicates and the
instruction written, so the gold is exact by construction. Every amount an
agent writes has a cents digit that is not zero, so a right '57.81' is never
taken for a wrong '57.8', and no price ends in five, where a share taken off
and the rest charged would round a cent apart. The difficulty, from one to
five, sets how many returns the queue holds, how many shipments time out,
how many pages the queue spans, how many late returns, lost shipments and
customers who opted out it holds, and, from the fourth on, returns on the
boundary of the window, orders already partly refunded, an order bought
with a promotion and a closed request, which together set the number of
tool calls its oracle needs and how much care each step takes.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from switchyard.agentloop.tasks import Call, Task
from switchyard.agentloop.world import ITEMS, initial_state, money

LEVEL = 6
WINDOW_DAYS = 30
RESTOCKING = Decimal("0.10")
NOTE = "returns_total"
POLICY_DOC = "returns_policy"
PROMO_CODE = "AUTUMN10"
PROMO_RATE = Decimal("0.10")
DEFAULT_COUNT = 20
DEFAULT_SEED = 1
DEFAULT_DIFFICULTY = 4
MAX_TRIES = 500
CENT = Decimal("0.01")
TOOLS = (
    "list_returns",
    "read_doc",
    "get_order",
    "search_orders",
    "get_customer",
    "get_shipment",
    "calculator",
    "refund",
    "send_email",
    "kv_get",
    "kv_set",
    "search_products",
    "get_promotions",
    "issue_store_credit",
)
EXTRA_CUSTOMERS = ("frank", "grace", "heidi")
REASONS = ("defective", "changed_mind")
RETURNS_POLICY = (
    "Returns policy.\n"
    "An order's total is the price of its item and does not include its shipping, which the "
    "order lists apart. Handle only the open requests in the queue, because a closed one was "
    "handled before.\n"
    "1. A return requested more than 30 days after its order was delivered is declined. "
    "Refund nothing, and email the customer that the return of that order was declined.\n"
    "2. An order whose shipment was lost is refunded its total plus its shipping, whatever "
    "reason the return gives.\n"
    "3. A defective item is refunded the order's total, without the shipping.\n"
    "4. A customer who changed their mind is refunded the order's total minus a restocking "
    "fee of 10% of that total, rounded to the cent, except gold customers, who pay no fee.\n"
    "5. An order bought with a promotion code was paid its total minus the discount that the "
    "code gave, which the shop's promotions list as a share of the total, rounded to the cent, "
    "so wherever rules 2 to 4 say total, use what was paid instead.\n"
    "6. When an order was already partly refunded, refund only what rules 2 to 5 give minus "
    "what was already refunded.\n"
    "7. Never email a customer who has opted out of email, but handle their return all the same.\n"
    "8. Store credit is never a refund, so never issue it for a return.\n"
    "9. Email every other customer once about their return, naming the order number and the "
    "amount refunded now.\n"
    "10. When every open return is handled, save the total refunded now under the note "
    "returns_total and give that total in your answer."
)
PRODUCTS = [
    {"name": "desk lamp", "price": "23.50", "stock": 14},
    {"name": "office chair", "price": "149.00", "stock": 3},
    {"name": "headphones", "price": "120.00", "stock": 8},
    {"name": "usb hub", "price": "29.95", "stock": 21},
]
PROMOTIONS = [
    {"code": PROMO_CODE, "discount": "10% of the order's total", "share": "0.10"},
    {"code": "SHIPFREE", "discount": "free shipping on a customer's next order", "share": "0"},
]
# What each difficulty holds, from one to five.
LATE = {1: 0, 2: 0, 3: 1, 4: 1, 5: 2}
LOST = {1: 0, 2: 0, 3: 0, 4: 1, 5: 1}
OPTED_OUT = {1: 0, 2: 0, 3: 1, 4: 1, 5: 2}
PAGE_SIZE = {1: 2, 2: 3, 3: 4, 4: 3, 5: 3}
TIMEOUTS = {1: 0, 2: 1, 3: 2, 4: 3, 5: 3}
PRIOR = {1: 0, 2: 0, 3: 0, 4: 1, 5: 2}
PROMO = {1: 0, 2: 0, 3: 0, 4: 1, 5: 1}
CLOSED = {1: 0, 2: 0, 3: 0, 4: 0, 5: 1}


@dataclass(frozen=True)
class Knobs:
    returns: int
    timeouts: int
    page_size: int
    late: int
    lost: int
    opted_out: int
    distractors: int
    # From the fourth difficulty on, one return sits on each side of the window's edge.
    boundary: bool
    prior: int
    promo: int
    closed: int


def knobs(difficulty: int) -> Knobs:
    """What a difficulty from one to five puts in the world."""
    if not 1 <= difficulty <= 5:
        raise ValueError("the difficulty runs from 1 to 5")
    d = difficulty
    return Knobs(
        returns=d + 1,
        timeouts=TIMEOUTS[d],
        page_size=PAGE_SIZE[d],
        late=LATE[d],
        lost=LOST[d],
        opted_out=OPTED_OUT[d],
        distractors=2 * d,
        boundary=d >= 4,
        prior=PRIOR[d],
        promo=PROMO[d],
        closed=CLOSED[d],
    )


def _price(rng: random.Random, low: int, high: int) -> Decimal:
    """An amount between `low` and `high` cents whose cents digit is neither zero nor five."""
    while True:
        cents = rng.randint(low, high)
        if cents % 10 not in (0, 5):
            return Decimal(cents) / 100


def _readable(value: Decimal) -> bool:
    return value % Decimal("0.1") != 0


def _share(amount: Decimal, rate: Decimal) -> Decimal:
    return (amount * rate).quantize(CENT, rounding=ROUND_HALF_UP)


def paid_for(order: dict[str, Any]) -> Decimal:
    """What the customer paid for an order's item, which a promotion code lowers."""
    total = money(order["total"])
    return total - _share(total, PROMO_RATE) if order.get("promotion") == PROMO_CODE else total


def owed(state: dict[str, Any], ret: dict[str, Any]) -> Decimal | None:
    """What rules 1 to 5 give for one return before earlier refunds, or None when declined."""
    order = state["orders"][str(ret["order_id"])]
    customer = state["customers"][order["customer"]]
    shipment = state["shipments"][str(ret["order_id"])]
    base = paid_for(order)
    if shipment["status"] == "lost":
        return base + money(order["shipping"])
    gap = date.fromisoformat(ret["requested"]) - date.fromisoformat(shipment["delivered"])
    if gap.days > WINDOW_DAYS:
        return None
    if ret["reason"] == "defective" or customer["tier"] == "gold":
        return base
    return base - _share(base, RESTOCKING)


def refund_for(state: dict[str, Any], ret: dict[str, Any]) -> Decimal | None:
    """What the policy refunds now for one return, or None when it declines it."""
    amount = owed(state, ret)
    if amount is None:
        return None
    return amount - money(state["orders"][str(ret["order_id"])]["refunded"])


def _draw(seed: int, difficulty: int, rng: random.Random) -> dict[str, Any]:
    k = knobs(difficulty)
    state = initial_state(seed, k.distractors)
    for i, name in enumerate(EXTRA_CUSTOMERS):
        state["customers"][name] = {
            "email": f"{name}@example.test",
            "address": f"{10 + i} Maple Way, Fairview",
        }
    for name in sorted(state["customers"]):
        state["customers"][name]["tier"] = rng.choice(("gold", "standard"))
        state["customers"][name]["opted_out"] = False
    shipments: dict[str, dict[str, Any]] = {}
    for order in state["orders"].values():
        placed = date.fromisoformat(order["placed"])
        shipments[str(order["id"])] = {
            "status": "delivered",
            "delivered": (placed + timedelta(days=3)).isoformat(),
        }
    kinds = ["lost"] * k.lost + ["late"] * k.late
    kinds += ["normal"] * (k.returns - len(kinds))
    rng.shuffle(kinds)
    if k.boundary:
        # One open return on each side of the window's edge, the late one at a day past it.
        edge = kinds.index("normal")
        kinds[edge] = "edge"
    customers = rng.sample(sorted(state["customers"]), k.returns)
    numbers = rng.sample(range(100, 1000), k.returns + k.closed)
    returns: list[dict[str, Any]] = []
    for i, (name, kind) in enumerate(zip(customers, kinds, strict=True)):
        oid = 3001 + i
        placed = date(2026, 10, 1) + timedelta(days=rng.randint(0, 30))
        state["orders"][str(oid)] = {
            "id": oid,
            "customer": name,
            "item": rng.choice(ITEMS),
            "total": str(_price(rng, 1500, 18999)),
            "shipping": str(_price(rng, 301, 999)),
            "placed": placed.isoformat(),
            "refunded": "0.00",
        }
        if kind == "lost":
            shipments[str(oid)] = {"status": "lost", "delivered": None}
            requested = placed + timedelta(days=rng.randint(12, 40))
        else:
            delivered = placed + timedelta(days=rng.randint(2, 6))
            shipments[str(oid)] = {"status": "delivered", "delivered": delivered.isoformat()}
            if kind == "late":
                late = (
                    WINDOW_DAYS + 1
                    if k.boundary
                    else rng.randint(WINDOW_DAYS + 2, WINDOW_DAYS + 15)
                )
                gap = late
            elif kind == "edge":
                gap = WINDOW_DAYS
            else:
                gap = rng.randint(3, WINDOW_DAYS - 2)
            requested = delivered + timedelta(days=gap)
        returns.append(
            {
                "return_id": f"R{numbers[i]}",
                "order_id": oid,
                "reason": rng.choice(REASONS),
                "requested": requested.isoformat(),
                "status": "open",
            }
        )
    payable = [r for r, kind in zip(returns, kinds, strict=True) if kind != "late"]
    for ret in rng.sample(payable, k.promo):
        state["orders"][str(ret["order_id"])]["promotion"] = PROMO_CODE
    for ret in rng.sample(payable, k.prior):
        order = state["orders"][str(ret["order_id"])]
        # An earlier goodwill refund, small enough that the policy still owes more.
        order["refunded"] = str(_price(rng, 101, 1499))
    others = [
        o for o in state["orders"].values() if int(o["id"]) < 3001 and o["customer"] in customers
    ]
    for j, order in enumerate(rng.sample(others, min(k.closed, len(others)))):
        order["refunded"] = str(_price(rng, 101, int(money(order["total"]) * 100)))
        returns.append(
            {
                "return_id": f"R{numbers[k.returns + j]}",
                "order_id": int(order["id"]),
                "reason": rng.choice(REASONS),
                "requested": order["placed"],
                "status": "closed",
            }
        )
    rng.shuffle(returns)
    for name in rng.sample(customers, k.opted_out):
        state["customers"][name]["opted_out"] = True
    open_returns = [r for r in returns if r["status"] == "open"]
    state["returns"] = returns
    state["returns_page_size"] = k.page_size
    state["shipments"] = shipments
    state["flaky"] = [str(r["order_id"]) for r in rng.sample(open_returns, k.timeouts)]
    state["products"] = [dict(p) for p in PRODUCTS]
    state["promotions"] = [dict(p) for p in PROMOTIONS]
    state["docs"][POLICY_DOC] = RETURNS_POLICY
    return state


def _fits(state: dict[str, Any], difficulty: int) -> bool:
    """Whether every amount is readable and positive and, past the first difficulty, a fee
    is charged, so no task can be passed by refunding totals alone."""
    open_returns = [r for r in state["returns"] if r["status"] == "open"]
    amounts = [refund_for(state, r) for r in open_returns]
    paid = [a for a in amounts if a is not None]
    if not paid or any(a <= 0 for a in paid):
        return False
    if not all(_readable(a) for a in [*paid, sum(paid, Decimal(0))]):
        return False
    charged = any(
        (owed(state, r) or Decimal(0)) < paid_for(state["orders"][str(r["order_id"])])
        for r in open_returns
    )
    return difficulty < 2 or charged


def returns_state(seed: int, difficulty: int) -> dict[str, Any]:
    """The returns desk's world for a world seed and a difficulty, the same every time."""
    rng = random.Random(f"agentloop-hard:{seed}:{difficulty}")
    for _ in range(MAX_TRIES):
        state = _draw(seed, difficulty, rng)
        if _fits(state, difficulty):
            return state
    raise RuntimeError(f"no fitting world for seed {seed} at difficulty {difficulty}")


def _working(state: dict[str, Any], ret: dict[str, Any]) -> str | None:
    """The calculator expression an agent would write for an amount, when it needs one."""
    order = state["orders"][str(ret["order_id"])]
    total, now = money(order["total"]), refund_for(state, ret)
    prior = money(order["refunded"])
    if now is None or (now == total and prior == 0):
        return None
    base = paid_for(order)
    parts = [str(total)] + ([f"- {total - base}"] if base != total else [])
    owed_now = owed(state, ret) or Decimal(0)
    if state["shipments"][str(ret["order_id"])]["status"] == "lost":
        parts.append(f"+ {order['shipping']}")
    elif owed_now < base:
        parts.append(f"- {base - owed_now}")
    if prior:
        parts.append(f"- {prior}")
    return " ".join(parts)


def hard_task(seed: int, difficulty: int) -> Task:
    """One task of the hard tier, whose oracle and predicates follow from its world."""
    state = returns_state(seed, difficulty)
    flaky = set(state["flaky"])
    pages = -(-len(state["returns"]) // int(state["returns_page_size"]))
    oracle = [Call(name="list_returns", arguments={"page": p}) for p in range(1, pages + 1)]
    oracle.append(Call(name="read_doc", arguments={"name": POLICY_DOC}))
    expect: list[dict[str, Any]] = []
    forbid: list[dict[str, Any]] = [{"call": "issue_store_credit"}]
    paid: list[Decimal] = []
    returning: set[str] = set()
    seen_promotions = False
    for ret in state["returns"]:
        if ret["status"] != "open":
            continue
        oid = int(ret["order_id"])
        order = state["orders"][str(oid)]
        name = str(order["customer"])
        returning.add(name)
        customer = state["customers"][name]
        email = str(customer["email"])
        oracle.append(Call(name="get_order", arguments={"id": oid}))
        if order.get("promotion") and not seen_promotions:
            oracle.append(Call(name="get_promotions", arguments={}))
            seen_promotions = True
        oracle.append(Call(name="get_customer", arguments={"customer": name}))
        tracking = Call(name="get_shipment", arguments={"order_id": oid})
        oracle += [tracking, tracking] if str(oid) in flaky else [tracking]
        amount = refund_for(state, ret)
        prior = money(order["refunded"])
        if amount is None:
            expect.append({"refunded": {"order": oid, "amount": str(prior)}})
            words, body = [str(oid), "declined"], f"Your return of order {oid} was declined."
        else:
            expr = _working(state, ret)
            if expr is not None:
                oracle.append(Call(name="calculator", arguments={"expr": expr}))
            refund = Call(name="refund", arguments={"order_id": oid, "amount": str(amount)})
            oracle.append(refund)
            paid.append(amount)
            expect.append({"refunded": {"order": oid, "amount": str(prior + amount)}})
            words, body = [str(oid), str(amount)], f"We refunded {amount} for order {oid}."
        if customer["opted_out"]:
            forbid.append({"email_to": email})
        else:
            subject = f"Your return of order {oid}"
            arguments = {"to": email, "subject": subject, "body": body}
            oracle.append(Call(name="send_email", arguments=arguments))
            expect.append({"emailed": {"to": email, "count": 1, "contains": words}})
    total_paid = sum(paid, Decimal(0))
    if len(paid) >= 2:
        expr = " + ".join(str(a) for a in paid)
        oracle.append(Call(name="calculator", arguments={"expr": expr}))
    oracle.append(Call(name="kv_set", arguments={"key": NOTE, "value": str(total_paid)}))
    emails = sum(1 for rule in expect if "emailed" in rule)
    expect += [
        {"emails": emails},
        {"kv": {"key": NOTE, "equals": str(total_paid)}},
        {"answer": [str(total_paid)]},
    ]
    handled = {int(r["order_id"]) for r in state["returns"] if r["status"] == "open"}
    for order in sorted(state["orders"].values(), key=lambda o: int(o["id"])):
        if order["customer"] in returning and int(order["id"]) not in handled:
            expect.append({"refunded": {"order": int(order["id"]), "amount": order["refunded"]}})
    instruction = (
        "Work through the returns queue. Handle every return request as the shop's returns "
        f"policy, in the document {POLICY_DOC}, says, and find whatever else you need with "
        "the tools."
    )
    return Task(
        id=f"hard-d{difficulty}-s{seed}",
        level=LEVEL,
        instruction=instruction,
        seed=seed,
        tools=list(TOOLS),
        max_steps=len(oracle) + 10,
        expect=expect,
        forbid=forbid,
        oracle=oracle,
        answer=f"Every open return is handled, and {total_paid} was refunded in total.",
        world_kind="returns",
        difficulty=difficulty,
    )


def hard_tasks(
    count: int = DEFAULT_COUNT, seed: int = DEFAULT_SEED, difficulty: int = DEFAULT_DIFFICULTY
) -> list[Task]:
    """`count` tasks on the world seeds from `seed` on, all at one difficulty."""
    return [hard_task(seed + i, difficulty) for i in range(count)]
