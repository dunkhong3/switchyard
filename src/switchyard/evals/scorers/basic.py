"""Scorers that need nothing but the answer and the gold (design section 14.4)."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from typing import Any, cast

import jsonschema

from switchyard.evals.scorers import Answer, scorer
from switchyard.evals.suites import Item

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def normalize(text: str) -> str:
    return " ".join(text.strip().lower().split()).strip(" .!")


@scorer("exact")
def exact(answer: Answer, item: Item, spec: Mapping[str, Any]) -> dict[str, Any]:
    return {"score": int(normalize(answer.text) == normalize(item.gold_text() or ""))}


def last_number(text: str) -> float | None:
    found = _NUMBER.findall(text)
    if not found:
        return None
    try:
        return float(found[-1].replace(",", ""))
    except ValueError:
        return None


@scorer("numeric")
def numeric(answer: Answer, item: Item, spec: Mapping[str, Any]) -> dict[str, Any]:
    """The number after the suite's pattern, or else the last number in the answer, within a tolerance."""
    value: float | None = None
    pattern = spec.get("extract")
    if pattern:
        match = re.findall(str(pattern), answer.text)
        if match:
            value = last_number(match[-1] if isinstance(match[-1], str) else match[-1][0])
    if value is None:
        value = last_number(answer.text)
    gold = last_number(item.gold_text() or "")
    tolerance = float(spec.get("tolerance", 1e-6))
    ok = (
        value is not None
        and gold is not None
        and math.isclose(value, gold, rel_tol=tolerance, abs_tol=tolerance)
    )
    return {"score": int(ok)}


def boxed(text: str) -> str | None:
    """The contents of the last \\boxed{...}, with nested braces counted."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth, i = 1, start + len("\\boxed{")
    begin = i
    while i < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    return text[begin : i - 1] if depth == 0 else None


_LATEX = [
    (re.compile(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}"), r"(\1)/(\2)"),
    (re.compile(r"\\sqrt\{([^{}]*)\}"), r"sqrt(\1)"),
    (re.compile(r"\\(left|right|,|!|;|\s)"), ""),
    (re.compile(r"\\(cdot|times)"), "*"),
    (re.compile(r"\\pi"), "pi"),
    (re.compile(r"\^\{([^{}]*)\}"), r"**(\1)"),
    (re.compile(r"\^"), "**"),
    (re.compile(r"\\text\{[^{}]*\}|\$|\\%|%"), ""),
]
# Only these characters and names reach sympy, because its parser evaluates
# Python, and an answer is text a model wrote.
_SAFE = re.compile(r"^[0-9a-zA-Z+\-*/().,\s]*$")
_ALLOWED_NAMES = {"sqrt", "pi", "E", "I", "oo"}


def math_text(answer: str) -> str:
    text = boxed(answer)
    if text is None:
        tail = re.split(r"(?i)answer\s*[:is]*", answer)[-1]
        text = tail.strip().splitlines()[-1] if tail.strip() else ""
    for pattern, replacement in _LATEX:
        text = pattern.sub(replacement, text)
    return text.replace("{", "(").replace("}", ")").strip().rstrip(".")


def _sympy(text: str) -> Any:
    if not _SAFE.match(text) or "__" in text:
        return None
    names = set(re.findall(r"[A-Za-z_]\w*", text))
    if any(len(n) > 1 and n not in _ALLOWED_NAMES for n in names):
        return None
    from sympy.parsing.sympy_parser import (
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    rules = (*standard_transformations, implicit_multiplication_application)
    try:
        return parse_expr(text, transformations=rules, evaluate=True)
    except Exception:  # sympy raises many kinds of errors on text that is not maths
        return None


@scorer("math_equiv")
def math_equiv(answer: Answer, item: Item, spec: Mapping[str, Any]) -> dict[str, Any]:
    """Equal after sympy simplification, falling back to comparing normalized strings."""
    ours, gold = math_text(answer.text), math_text(f"\\boxed{{{item.gold_text() or ''}}}")
    if normalize(ours).replace(" ", "") == normalize(gold).replace(" ", ""):
        return {"score": 1}
    a, b = _sympy(ours), _sympy(gold)
    if a is None or b is None:
        return {"score": 0}
    from sympy import simplify

    try:
        return {"score": int(bool(simplify(a - b) == 0))}
    except Exception:  # an expression sympy cannot subtract or simplify is not equal
        return {"score": 0}


_MCQ = [
    re.compile(r"(?i)answer\s*(?:is|:)?\s*\(?([A-J])\)?(?![A-Za-z])"),
    re.compile(r"\(([A-J])\)"),
    re.compile(r"^\s*([A-J])[.):]", re.MULTILINE),
    re.compile(r"^\s*([A-J])\s*$", re.MULTILINE),
]


@scorer("mcq")
def mcq(answer: Answer, item: Item, spec: Mapping[str, Any]) -> dict[str, Any]:
    for pattern in _MCQ:
        found = pattern.findall(answer.text)
        if found:
            return {"score": int(found[-1].upper() == (item.gold_text() or "").upper())}
    return {"score": 0}


def _field(value: Any) -> Any:
    if isinstance(value, str):
        return normalize(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


@scorer("schema_fields")
def schema_fields(answer: Answer, item: Item, spec: Mapping[str, Any]) -> dict[str, Any]:
    """Schema validity, and the F1 of fields whose values match the gold."""
    gold = cast(
        dict[str, Any],
        item.gold if isinstance(item.gold, dict) else json.loads(item.gold_text() or "{}"),
    )
    text = answer.text.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        value: Any = json.loads(text)
    except json.JSONDecodeError:
        return {"valid": False, "f1": 0.0, "score": 0}
    schema = spec.get("schema")
    valid = isinstance(value, dict)
    if valid and schema is not None:
        try:
            jsonschema.validate(value, cast(dict[str, Any], schema))
        except jsonschema.ValidationError:
            valid = False
    got = cast(dict[str, Any], value) if isinstance(value, dict) else {}
    matched = sum(1 for k, v in gold.items() if k in got and _field(got[k]) == _field(v))
    precision = matched / len(got) if got else 0.0
    recall = matched / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"valid": valid, "f1": round(f1, 6), "score": int(valid and f1 == 1.0)}


def _args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return cast(dict[str, Any], raw)
    try:
        value: Any = json.loads(str(raw or "{}"))
    except json.JSONDecodeError:
        return {}
    return cast(dict[str, Any], value) if isinstance(value, dict) else {}


def _same(value: Any, allowed: Any, possible: bool) -> bool:
    options = cast(list[Any], allowed) if possible and isinstance(allowed, list) else [allowed]
    return any(_field(value) == _field(option) for option in options)


def _optional(allowed: Any, possible: bool) -> bool:
    """BFCL marks an argument that may be left out by listing an empty string among its values."""
    return possible and isinstance(allowed, list) and "" in cast(list[Any], allowed)


@scorer("ast_match")
def ast_match(answer: Answer, item: Item, spec: Mapping[str, Any]) -> dict[str, Any]:
    """Every gold call made with the same name and arguments, where BFCL lists the values it allows."""
    gold = cast(list[dict[str, Any]], item.gold or [])
    calls = answer.tool_calls
    possible = bool(item.meta.get("possible"))
    if len(calls) != len(gold):
        return {"score": 0}
    remaining = list(calls)
    for want in gold:
        hit = None
        for got in remaining:
            if got.get("name") != want["name"]:
                continue
            args, expected = _args(got.get("arguments")), _args(want.get("arguments"))
            required = {k for k, v in expected.items() if not _optional(v, possible)}
            if not required <= set(args) or not set(args) <= set(expected):
                continue
            if all(_same(args[k], expected[k], possible) for k in args):
                hit = got
                break
        if hit is None:
            return {"score": 0}
        remaining.remove(hit)
    return {"score": 1}


@scorer("fact_recall")
def fact_recall(answer: Answer, item: Item, spec: Mapping[str, Any]) -> dict[str, Any]:
    """The share of planted facts the answer keeps, with numbers and case normalized, and its length."""
    facts = [str(f) for f in spec.get("facts") or item.meta.get("facts") or []]
    text = normalize(answer.text).replace(",", "")
    found = sum(1 for f in facts if normalize(f).replace(",", "") in text)
    words = len(answer.text.split())
    limit = int(spec.get("max_words", 10**9))
    recall = found / len(facts) if facts else 0.0
    return {
        "recall": round(recall, 6),
        "within_limit": words <= limit,
        "score": int(recall == 1.0 and words <= limit),
    }
