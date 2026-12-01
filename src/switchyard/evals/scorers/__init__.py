"""Scorers, which turn an answer into numbers, and the acceptability rule over them (design section 14.4).

A scorer returns a small dict, such as `{"score": 1}` or `{"valid": True,
"f1": 0.8}`, and each suite says which outputs make an answer acceptable
with a short expression like `f1 >= 0.95 and valid`. Expressions are read
by a tiny evaluator that allows only names, constants, comparisons and
`and`, `or` and `not`, so a suite file can never run code.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from switchyard.evals.suites import Item, Suite

SCORER_VERSION = "scorers-2026-11"


@dataclass(frozen=True)
class Answer:
    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=lambda: list[dict[str, Any]]())
    finish_reason: str | None = None


Scorer = Callable[[Answer, Item, Mapping[str, Any]], dict[str, Any]]
SCORERS: dict[str, Scorer] = {}
JUDGE_SCORERS = frozenset({"judge_pairwise", "judge_rubric"})


def scorer(name: str) -> Callable[[Scorer], Scorer]:
    def register(fn: Scorer) -> Scorer:
        SCORERS[name] = fn
        return fn

    return register


def spec_for(item: Item, suite: Suite) -> dict[str, Any]:
    return item.scorer if suite.scorer.get("type") == "per_item" and item.scorer else suite.scorer


def rule_for(item: Item, suite: Suite) -> str:
    return item.acceptable or (
        "score == 1" if suite.scorer.get("type") == "per_item" else suite.acceptable
    )


def score(answer: Answer, item: Item, suite: Suite) -> dict[str, Any]:
    from switchyard.evals.scorers import basic as _basic
    from switchyard.evals.scorers import code as _code
    from switchyard.evals.scorers import ifeval as _ifeval

    del _basic, _code, _ifeval
    spec = spec_for(item, suite)
    fn = SCORERS.get(str(spec.get("type")))
    if fn is None:
        raise ValueError(f"unknown scorer {spec.get('type')}")
    return fn(answer, item, spec)


_COMPARE: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


def _eval(node: ast.AST, names: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval(node.body, names)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in names:
            raise ValueError(f"unknown name {node.id} in an acceptability rule")
        return names[node.id]
    if isinstance(node, ast.Tuple | ast.List):
        return tuple(_eval(e, names) for e in node.elts)
    if isinstance(node, ast.BoolOp):
        values = [_eval(v, names) for v in node.values]
        return all(values) if isinstance(node.op, ast.And) else any(values)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _eval(node.operand, names)
    if isinstance(node, ast.Compare):
        left = _eval(node.left, names)
        for op, comparator in zip(node.ops, node.comparators, strict=True):
            right = _eval(comparator, names)
            check = _COMPARE.get(type(op))
            if check is None or not check(left, right):
                return False
            left = right
        return True
    raise ValueError(f"{type(node).__name__} is not allowed in an acceptability rule")


def acceptable(rule: str, outputs: Mapping[str, Any]) -> bool:
    """Whether the scorer outputs meet the rule, such as `score == 1` or `judge in ('win', 'tie')`."""
    return bool(_eval(ast.parse(rule, mode="eval"), outputs))
