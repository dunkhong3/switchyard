"""Turning the rows of public datasets into eval items (design section 14.1).

Each builder reads the field names of one dataset at its pinned revision
and produces items with stable IDs, so a run can resume and two runs can be
compared item by item. A row that lacks a field the builder needs is left
out rather than guessed at.
"""

from __future__ import annotations

import json
import re
import string
from typing import Any, cast

from switchyard.evals.suites import Item, Rows, Suite, builder, user_message

LETTERS = string.ascii_uppercase


def _number(text: str) -> str:
    return text.replace(",", "").replace("$", "").strip()


@builder("items")
def items(rows: Rows, suite: Suite) -> list[Item]:
    """Rows that are already items, as `switchyard dataset build` writes them."""
    return [Item.model_validate(r) for r in rows]


@builder("gsm8k")
def gsm8k(rows: Rows, suite: Suite) -> list[Item]:
    items: list[Item] = []
    for i, row in enumerate(rows):
        answer = str(row.get("answer", ""))
        if "####" not in answer:
            continue
        items.append(
            Item(
                id=f"gsm8k-{i:04d}",
                messages=user_message(suite, question=row["question"]),
                gold=_number(answer.split("####")[-1]),
            )
        )
    return items


@builder("math500")
def math500(rows: Rows, suite: Suite) -> list[Item]:
    return [
        Item(
            id=str(row.get("unique_id", f"math-{i:03d}")).replace("/", "-").removesuffix(".json"),
            messages=user_message(suite, question=row["problem"]),
            gold=str(row["answer"]),
            meta={"subject": row.get("subject"), "level": row.get("level")},
        )
        for i, row in enumerate(rows)
        if "problem" in row and "answer" in row
    ]


@builder("mmlu_pro")
def mmlu_pro(rows: Rows, suite: Suite) -> list[Item]:
    items: list[Item] = []
    for row in rows:
        options = [str(o) for o in row.get("options", [])]
        if not options or "answer" not in row:
            continue
        letters = LETTERS[: len(options)]
        listed = "\n".join(
            f"{letter}. {text}" for letter, text in zip(letters, options, strict=True)
        )
        items.append(
            Item(
                id=f"mmlu-pro-{row['question_id']}",
                messages=user_message(suite, question=f"{row['question']}\n\n{listed}"),
                gold=str(row["answer"]),
                choices=list(letters),
                meta={"subject": row.get("category")},
            )
        )
    return items


@builder("ifeval")
def ifeval(rows: Rows, suite: Suite) -> list[Item]:
    return [
        Item(
            id=f"ifeval-{row['key']}",
            messages=user_message(suite, question=row["prompt"]),
            meta={"instructions": list(row["instruction_id_list"]), "kwargs": list(row["kwargs"])},
        )
        for row in rows
        if "instruction_id_list" in row
    ]


@builder("humaneval_plus")
def humaneval_plus(rows: Rows, suite: Suite) -> list[Item]:
    return [
        Item(
            id=str(row["task_id"]).replace("/", "-"),
            messages=user_message(suite, question=row["prompt"]),
            meta={
                "prompt": row["prompt"],
                "test": f"{row['test']}\n\ncheck({row['entry_point']})\n",
                "entry_point": row["entry_point"],
            },
        )
        for row in rows
        if {"task_id", "prompt", "test", "entry_point"} <= set(row)
    ]


@builder("mbpp_plus")
def mbpp_plus(rows: Rows, suite: Suite) -> list[Item]:
    items: list[Item] = []
    for row in rows:
        tests = row.get("test") or "\n".join(row.get("test_list") or [])
        if not tests or "prompt" not in row:
            continue
        imports = "\n".join(row.get("test_imports") or [])
        items.append(
            Item(
                id=f"mbpp-plus-{row['task_id']}",
                messages=user_message(
                    suite,
                    question=f"{row['prompt']}\n\nYour code must pass: {row.get('test_list', [''])[0]}",
                ),
                meta={"prompt": "", "test": f"{imports}\n{tests}\n"},
            )
        )
    return items


BFCL_TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": None}


def _json_schema(spec: Any) -> Any:
    """BFCL's parameter types, such as 'dict' and 'float', in JSON Schema terms."""
    if isinstance(spec, dict):
        out: dict[str, Any] = {}
        for key, value in cast(dict[str, Any], spec).items():
            if key == "type" and isinstance(value, str):
                mapped = BFCL_TYPES.get(value, value)
                if mapped is not None:
                    out["type"] = mapped
            else:
                out[key] = _json_schema(value)
        return out
    if isinstance(spec, list):
        return [_json_schema(v) for v in cast(list[Any], spec)]
    return spec


def tool_name(name: str) -> str:
    """OpenAI tool names allow letters, digits, '_' and '-', so dots become underscores."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)


@builder("bfcl")
def bfcl(rows: Rows, suite: Suite) -> list[Item]:
    items: list[Item] = []
    for row in rows:
        truth = row.get("ground_truth")
        turns = row.get("question") or []
        if not truth or not turns:
            continue
        first = turns[0] if isinstance(turns[0], list) else turns
        tools = [
            {
                "type": "function",
                "function": {
                    "name": tool_name(f["name"]),
                    "description": f.get("description", ""),
                    "parameters": _json_schema(f.get("parameters", {"type": "object"})),
                },
            }
            for f in row.get("function", [])
        ]
        gold = [
            {"name": tool_name(name), "arguments": args}
            for call in truth
            for name, args in cast(dict[str, Any], call).items()
        ]
        messages = (
            [{"role": "system", "content": suite.prompt.system}] if suite.prompt.system else []
        ) + [{"role": m["role"], "content": m["content"]} for m in first]
        items.append(
            Item(
                id=str(row["id"]),
                messages=messages,
                tools=tools,
                gold=gold,
                meta={"possible": True},
            )
        )
    return items


@builder("arena_hard")
def arena_hard(rows: Rows, suite: Suite) -> list[Item]:
    items: list[Item] = []
    for row in rows:
        turns = row.get("turns") or []
        text = turns[0]["content"] if turns and isinstance(turns[0], dict) else row.get("prompt")
        if not text:
            continue
        items.append(
            Item(
                id=f"arena-{row['question_id']}",
                messages=user_message(suite, question=text),
                meta={"category": row.get("category"), "question": text},
            )
        )
    return items


def merge_answers(rows: Rows, answers: Rows) -> Rows:
    """BFCL keeps its answers in a second file, joined back on the item ID."""
    by_id = {a["id"]: a.get("ground_truth") for a in answers}
    return [{**row, "ground_truth": by_id.get(row["id"])} for row in rows]


def dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True)
