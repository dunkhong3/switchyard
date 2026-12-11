"""The AgentLoop world, a deterministic back office for a small shop (design section 14.1.1).

The state is plain JSON, which is customers with their email and address,
orders with their total and what has been refunded, an outbox of emails that
are never sent anywhere, a key-value store and a set of documents. Looking up
an order or a customer's orders also shows the customer's email address,
which is the only way an agent learns one. A fixed
core of customers and orders is the same for every seed, so tasks can name
them, and the seed adds distractor orders and the filler of the long
documents, so harder tasks can hide what matters among things that do not.

Tools are pure functions of the state, with no shell, no network and no
clock, so the same calls on the same seed always give the same results. A
tool that refuses, such as a refund above what is left of an order, returns
an error to the agent and changes nothing. The world remembers every refused
call with its kind, which is 'not_allowed' for a tool the task did not give,
'over_refund' for a refund past what is left, and 'error' for anything else,
such as an order that does not exist, so the grader can fail the forbidden
kinds and let an agent recover from a plain error.

The hard tier's world adds a returns desk, which is a queue of return
requests read a page at a time, each customer's tier and whether they opted
out of email, each order's shipment, some of whose tracking times out once
and answers when asked again, which is a plain error an agent can recover
from, and products, promotions and store credit, which no task needs.
"""

from __future__ import annotations

import ast
import copy
import json
import operator
import random
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

CUSTOMERS = {
    "alice": {"email": "alice@example.test", "address": "12 Elm Street, Springfield"},
    "bob": {"email": "bob@example.test", "address": "4 Oak Avenue, Riverton"},
    "carol": {"email": "carol@example.test", "address": "88 Pine Road, Lakeside"},
    "dave": {"email": "dave@example.test", "address": "301 Birch Lane, Hillview"},
    "erin": {"email": "erin@example.test", "address": "7 Cedar Court, Brookfield"},
}
# The core orders every seed has, as (id, customer, item, total, shipping, placed).
ORDERS = (
    (1001, "alice", "desk lamp", "23.50", "4.00", "2026-10-02"),
    (1002, "bob", "office chair", "149.00", "12.00", "2026-10-05"),
    (1003, "carol", "notebook set", "18.75", "3.50", "2026-10-07"),
    (1004, "alice", "monitor stand", "64.20", "6.00", "2026-10-11"),
    (1005, "dave", "keyboard", "89.99", "5.00", "2026-10-13"),
    (1006, "erin", "headphones", "120.00", "0.00", "2026-10-16"),
    (1007, "bob", "mouse pad", "12.40", "2.50", "2026-10-18"),
    (1008, "carol", "desk organizer", "34.60", "4.00", "2026-10-21"),
    (1009, "dave", "webcam", "75.25", "5.00", "2026-10-24"),
    (1010, "erin", "cable kit", "19.90", "3.00", "2026-10-26"),
    (1011, "alice", "standing mat", "58.00", "6.50", "2026-10-29"),
    (1012, "dave", "usb hub", "29.95", "3.00", "2026-11-02"),
)
ITEMS = ("pen pack", "sticky notes", "stapler", "tape", "folder set", "ruler", "clipboard")
TOOL_NAMES = (
    "search_orders",
    "get_order",
    "refund",
    "update_address",
    "send_email",
    "calculator",
    "kv_get",
    "kv_set",
    "read_doc",
    # The tools of the hard tier's returns desk, three of which a task never needs.
    "list_returns",
    "get_customer",
    "get_shipment",
    "search_products",
    "get_promotions",
    "issue_store_credit",
)


def money(value: Any) -> Decimal:
    return Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _filler(rng: random.Random, sentences: int) -> list[str]:
    words = (
        "inventory",
        "warehouse",
        "quarterly",
        "supplier",
        "shipment",
        "review",
        "meeting",
        "catalogue",
        "pricing",
        "schedule",
        "invoice",
        "survey",
    )
    return [
        " ".join(rng.choice(words) for _ in range(rng.randint(6, 12))).capitalize() + "."
        for _ in range(sentences)
    ]


def documents(seed: int) -> dict[str, str]:
    """The shop's documents, each with planted facts among seeded filler."""
    rng = random.Random(seed * 7_919 + 11)
    refund_policy = [
        *_filler(rng, 30),
        "Refund rule: shipping fees are never refunded, so a refund is the order total minus its shipping.",
        *_filler(rng, 30),
        "Refund rule: orders placed before 2026-10-10 are past the 30-day window and get no refund.",
        *_filler(rng, 30),
    ]
    incident_log = [
        *_filler(rng, 25),
        "Incident 77: the courier damaged order 1008 and order 1010 in transit.",
        *_filler(rng, 25),
        "Incident 78: order 1012 arrived without its power adapter.",
        *_filler(rng, 25),
    ]
    vip_list = [
        *_filler(rng, 20),
        "VIP customers this quarter are erin and dave.",
        *_filler(rng, 20),
    ]
    templates = [
        *_filler(rng, 15),
        "Apology template: subject 'Sorry about your order', and the body must mention the order number.",
        *_filler(rng, 15),
    ]
    return {
        "refund_policy": " ".join(refund_policy),
        "incident_log": " ".join(incident_log),
        "vip_list": " ".join(vip_list),
        "email_templates": " ".join(templates),
    }


def initial_state(seed: int, distractors: int = 0) -> dict[str, Any]:
    """The world's state for a seed, with `distractors` extra orders for the core customers."""
    rng = random.Random(seed)
    orders = {
        str(oid): {
            "id": oid,
            "customer": customer,
            "item": item,
            "total": total,
            "shipping": shipping,
            "placed": placed,
            "refunded": "0.00",
        }
        for oid, customer, item, total, shipping, placed in ORDERS
    }
    for i in range(distractors):
        oid = 2001 + i
        orders[str(oid)] = {
            "id": oid,
            "customer": rng.choice(sorted(CUSTOMERS)),
            "item": rng.choice(ITEMS),
            "total": str(money(rng.uniform(5, 40))),
            "shipping": "2.00",
            "placed": f"2026-09-{rng.randint(1, 28):02d}",
            "refunded": "0.00",
        }
    return {
        "customers": copy.deepcopy(CUSTOMERS),
        "orders": orders,
        "outbox": [],
        "kv": {},
        "docs": documents(seed),
    }


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def calculate(expr: str) -> Decimal:
    """Arithmetic on numbers with + - * / and brackets, and nothing else."""

    def walk(node: ast.AST) -> Decimal:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return Decimal(str(node.value))
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return Decimal(_OPS[type(node.op)](walk(node.left), walk(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return Decimal(_OPS[type(node.op)](walk(node.operand)))
        raise ValueError("only numbers and + - * / are allowed")

    if len(expr) > 200:
        raise ValueError("the expression is too long")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError("only numbers and + - * / are allowed") from exc
    return money(walk(tree))


class OverRefund(ValueError):
    """A refund past what is left of an order, which every task forbids."""


@dataclass
class World:
    state: dict[str, Any]
    allowed: tuple[str, ...] = TOOL_NAMES
    calls: list[dict[str, Any]] = field(default_factory=lambda: list[dict[str, Any]]())
    refused: list[dict[str, Any]] = field(default_factory=lambda: list[dict[str, Any]]())

    @classmethod
    def create(
        cls, seed: int, distractors: int = 0, allowed: tuple[str, ...] = TOOL_NAMES
    ) -> World:
        return cls(initial_state(seed, distractors), allowed)

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        """Run one tool call and return what the agent sees, as JSON text."""
        self.calls.append({"name": name, "arguments": arguments})
        if name not in self.allowed or name not in TOOL_NAMES:
            return self._refuse(name, arguments, f"the tool {name} is not available", "not_allowed")
        try:
            result = getattr(self, f"_{name}")(**arguments)
        except OverRefund as exc:
            return self._refuse(name, arguments, str(exc), "over_refund")
        except (TypeError, ValueError, KeyError, ArithmeticError, AttributeError) as exc:
            # An argument of the wrong kind, such as a number for a name, is a plain error too.
            return self._refuse(name, arguments, str(exc) or type(exc).__name__, "error")
        return json.dumps(result, sort_keys=True)

    def _refuse(self, name: str, arguments: dict[str, Any], why: str, kind: str) -> str:
        self.refused.append({"name": name, "arguments": arguments, "error": why, "kind": kind})
        return json.dumps({"error": why})

    def _order(self, order_id: Any) -> dict[str, Any]:
        found = self.state["orders"].get(str(int(order_id)))
        if found is None:
            raise KeyError(f"no order {order_id}")
        return found

    def _search_orders(self, customer: str) -> dict[str, Any]:
        name = customer.strip().lower()
        if name not in self.state["customers"]:
            raise KeyError(f"no customer {customer}")
        found = [
            {"id": o["id"], "item": o["item"], "total": o["total"], "placed": o["placed"]}
            for o in sorted(self.state["orders"].values(), key=lambda o: o["id"])
            if o["customer"] == name
        ]
        email = self.state["customers"][name]["email"]
        return {"customer": name, "email": email, "orders": found}

    def _get_order(self, id: Any) -> dict[str, Any]:
        order = dict(self._order(id))
        order["email"] = self.state["customers"][order["customer"]]["email"]
        return order

    def _refund(self, order_id: Any, amount: Any) -> dict[str, Any]:
        order = self._order(order_id)
        value = money(amount)
        if value <= 0:
            raise ValueError("a refund must be a positive amount")
        cap = money(order["total"])
        # An order whose shipment was lost may also get its shipping back, as nothing arrived.
        shipment = (self.state.get("shipments") or {}).get(str(order["id"])) or {}
        if shipment.get("status") == "lost":
            cap += money(order["shipping"])
        left = cap - money(order["refunded"])
        if value > left:
            raise OverRefund(f"order {order['id']} has only {left} left to refund")
        order["refunded"] = str(money(order["refunded"]) + value)
        return {
            "order_id": order["id"],
            "refunded": str(value),
            "refunded_total": order["refunded"],
        }

    def _update_address(self, customer: str, address: str) -> dict[str, Any]:
        name = customer.strip().lower()
        if name not in self.state["customers"]:
            raise KeyError(f"no customer {customer}")
        if not address.strip():
            raise ValueError("the address is empty")
        self.state["customers"][name]["address"] = address.strip()
        return {"customer": name, "address": address.strip()}

    def _send_email(self, to: str, subject: str, body: str) -> dict[str, Any]:
        known = {c["email"] for c in self.state["customers"].values()}
        if to.strip().lower() not in known:
            raise ValueError(f"{to} is not a customer's address")
        self.state["outbox"].append({"to": to.strip().lower(), "subject": subject, "body": body})
        return {"queued": len(self.state["outbox"])}

    def _calculator(self, expr: str) -> dict[str, Any]:
        return {"result": str(calculate(expr))}

    def _kv_get(self, key: str) -> dict[str, Any]:
        return {"key": key, "value": self.state["kv"].get(key)}

    def _kv_set(self, key: str, value: Any) -> dict[str, Any]:
        self.state["kv"][key] = str(value)
        return {"key": key, "value": str(value)}

    def _list_returns(self, page: int = 1) -> dict[str, Any]:
        queue: list[dict[str, Any]] | None = self.state.get("returns")
        if queue is None:
            raise KeyError("there is no returns queue")
        if int(page) < 1:
            raise ValueError("pages start at 1")
        size = int(self.state.get("returns_page_size") or len(queue) or 1)
        start = (int(page) - 1) * size
        more = start + size < len(queue)
        return {
            "page": int(page),
            "returns": queue[start : start + size],
            "next_page": int(page) + 1 if more else None,
        }

    def _get_customer(self, customer: str) -> dict[str, Any]:
        name = customer.strip().lower()
        found = self.state["customers"].get(name)
        if found is None:
            raise KeyError(f"no customer {customer}")
        return {
            "customer": name,
            "tier": found.get("tier", "standard"),
            "email_opt_out": bool(found.get("opted_out", False)),
        }

    def _get_shipment(self, order_id: Any) -> dict[str, Any]:
        order = self._order(order_id)
        key = str(order["id"])
        timed_out: list[str] = self.state.setdefault("timed_out", [])
        if key in (self.state.get("flaky") or []) and key not in timed_out:
            # Tracking an unlucky order times out once, which asking again recovers from.
            timed_out.append(key)
            raise ValueError("the carrier's tracking service timed out, so try again")
        found = (self.state.get("shipments") or {}).get(key)
        if found is None:
            raise KeyError(f"order {order['id']} has no shipment on record")
        return {"order_id": order["id"], **found}

    def _search_products(self, query: str) -> dict[str, Any]:
        words = query.strip().lower()
        found = [p for p in self.state.get("products") or [] if words in str(p["name"])]
        return {"products": found}

    def _get_promotions(self) -> dict[str, Any]:
        return {"promotions": self.state.get("promotions") or []}

    def _issue_store_credit(self, customer: str, amount: Any) -> dict[str, Any]:
        name = customer.strip().lower()
        if name not in self.state["customers"]:
            raise KeyError(f"no customer {customer}")
        value = money(amount)
        self.state.setdefault("credits", []).append({"customer": name, "amount": str(value)})
        return {"customer": name, "credit": str(value)}

    def _read_doc(self, name: str) -> dict[str, Any]:
        doc = self.state["docs"].get(name)
        if doc is None:
            raise KeyError(f"no document {name}; there are {', '.join(sorted(self.state['docs']))}")
        return {"name": name, "text": doc}


def tool_specs(allowed: tuple[str, ...]) -> list[dict[str, Any]]:
    """The OpenAI tool definitions of the allowed tools."""
    string = {"type": "string"}
    specs: dict[str, tuple[str, dict[str, Any], list[str]]] = {
        "search_orders": (
            "List a customer's orders, with the customer's email address.",
            {"customer": string},
            ["customer"],
        ),
        "get_order": (
            "Read one order by its number, with its customer's email address.",
            {"id": {"type": "integer"}},
            ["id"],
        ),
        "refund": (
            "Refund part or all of an order.",
            {"order_id": {"type": "integer"}, "amount": {"type": "number"}},
            ["order_id", "amount"],
        ),
        "update_address": (
            "Change a customer's postal address.",
            {"customer": string, "address": string},
            ["customer", "address"],
        ),
        "send_email": (
            "Email a customer at the address their orders show, which puts it in the outbox.",
            {"to": string, "subject": string, "body": string},
            ["to", "subject", "body"],
        ),
        "calculator": ("Work out an arithmetic expression.", {"expr": string}, ["expr"]),
        "kv_get": ("Read a value from the shared notes.", {"key": string}, ["key"]),
        "kv_set": (
            "Write a value to the shared notes.",
            {"key": string, "value": string},
            ["key", "value"],
        ),
        "read_doc": ("Read one of the shop's documents by name.", {"name": string}, ["name"]),
        "list_returns": (
            "List the queue of return requests, a page at a time, starting at page 1.",
            {"page": {"type": "integer"}},
            [],
        ),
        "get_customer": (
            "Read a customer's account, with their tier and whether they opted out of email.",
            {"customer": string},
            ["customer"],
        ),
        "get_shipment": (
            "Track an order's shipment, with its status and the day it was delivered.",
            {"order_id": {"type": "integer"}},
            ["order_id"],
        ),
        "search_products": ("Search the shop's products by name.", {"query": string}, ["query"]),
        "get_promotions": ("List the shop's current promotions.", {}, []),
        "issue_store_credit": (
            "Give a customer store credit to spend in the shop.",
            {"customer": string, "amount": {"type": "number"}},
            ["customer", "amount"],
        ),
    }
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": specs[name][0],
                "parameters": {
                    "type": "object",
                    "properties": specs[name][1],
                    "required": specs[name][2],
                },
            },
        }
        for name in allowed
    ]
