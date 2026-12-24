"""What a fake model says, decided by planted skills so tests know the truth in advance.

For an item with a gold answer, the fake returns it when a stable hash of
(seed, model, item) falls under the model's skill for the task, and a
plausible wrong answer otherwise (design section 10.7). JSON tasks return
schema-valid JSON except at the profile's error rate, tool tasks pick the
right call with the same probability, and judge requests return the gold
verdict at the judge's accuracy. Nothing here sleeps or keeps state.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any, cast

from switchyard.core.rng import derive_seed, stable_unit
from switchyard.core.types import (
    CanonicalRequest,
    FinishReason,
    TokenLogprob,
    ToolCall,
    ToolResultPart,
    ToolSpec,
    TopLogprob,
)
from switchyard.providers.fake.profile import FakeModelProfile

_WORDS = [
    "the",
    "plan",
    "looks",
    "sound",
    "and",
    "the",
    "numbers",
    "line",
    "up",
    "with",
    "what",
    "we",
    "expected",
    "so",
    "we",
    "can",
    "move",
    "ahead",
    "with",
    "the",
    "next",
    "step",
    "while",
    "keeping",
    "an",
    "eye",
    "on",
    "cost",
    "latency",
    "and",
    "quality",
    "over",
    "time",
]


@dataclass
class FakeAnswer:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=lambda: list[ToolCall]())
    reasoning: str | None = None
    signature: str | None = None
    finish_reason: FinishReason = "stop"
    stop_sequence: str | None = None
    correct: bool | None = None
    logprobs: list[TokenLogprob] | None = None


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4)) if text else 0


def prompt_tokens(req: CanonicalRequest) -> int:
    total = 0
    for block in req.system:
        total += 4 + sum(estimate_tokens(p.text) for p in block.parts)
    for message in req.messages:
        total += 4 + estimate_tokens(message.text())
        for part in message.parts:
            if isinstance(part, ToolResultPart):
                total += sum(estimate_tokens(getattr(c, "text", "")) for c in part.content)
        for call in message.tool_calls:
            total += estimate_tokens(call.name + call.arguments)
    if req.tools:
        total += estimate_tokens(json.dumps([t.model_dump() for t in req.tools], sort_keys=True))
    return max(total, 1)


def infer_task(req: CanonicalRequest) -> str:
    if req.controls.task:
        return req.controls.task
    if req.tools:
        return "tool_step"
    fmt = req.params.response_format
    if fmt is not None and fmt.type != "text":
        return "extract"
    return "chat"


def _last_user_text(req: CanonicalRequest) -> str:
    for message in reversed(req.messages):
        if message.role == "user":
            return message.text()
    return ""


def _item_key(req: CanonicalRequest, meta: dict[str, str]) -> str:
    if "eval_item_id" in meta:
        return meta["eval_item_id"]
    text = _last_user_text(req) or json.dumps(
        [m.model_dump() for m in req.messages], sort_keys=True
    )
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def schema_instance(schema: dict[str, Any], rng: random.Random, depth: int = 0) -> Any:
    """Build a small value that validates against a JSON Schema, for answers without gold."""
    if "enum" in schema:
        return cast(list[Any], schema["enum"])[0]
    if "const" in schema:
        return schema["const"]
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next((k for k in cast(list[str], kind) if k != "null"), "null")
    if "anyOf" in schema or "oneOf" in schema:
        options = cast(list[dict[str, Any]], schema.get("anyOf") or schema.get("oneOf"))
        return schema_instance(options[0], rng, depth + 1)
    if kind == "object" or "properties" in schema:
        props = cast(dict[str, dict[str, Any]], schema.get("properties") or {})
        required = cast(list[str], schema.get("required") or list(props))
        return {
            name: schema_instance(props.get(name, {}), rng, depth + 1)
            for name in required
            if depth < 6
        }
    if kind == "array":
        items = cast(dict[str, Any], schema.get("items") or {})
        count = max(int(schema.get("minItems", 1)), 1)
        return [schema_instance(items, rng, depth + 1) for _ in range(count)]
    if kind == "integer":
        return int(schema.get("minimum", rng.randint(1, 99)))
    if kind == "number":
        return float(schema.get("minimum", round(rng.uniform(1, 99), 2)))
    if kind == "boolean":
        return True
    if kind == "null":
        return None
    return "value"


def perturb_text(gold: str, rng: random.Random, choices: list[str]) -> str:
    """Return a plausible wrong answer, a nearby number, another choice or a refusal."""
    others = [c for c in choices if c.strip() and c.strip() not in gold]
    if others:
        wrong = rng.choice(others)
        return (
            gold.replace(next((c for c in choices if c in gold), gold), wrong)
            if gold in choices
            else wrong
        )
    numbers = list(re.finditer(r"-?\d+(?:\.\d+)?", gold))
    if numbers:
        last = numbers[-1]
        value = float(last.group())
        offset = rng.choice([-3, -2, -1, 1, 2, 3, 7, 10])
        new = value + offset
        shown = str(int(new)) if "." not in last.group() else f"{new:.2f}"
        return gold[: last.start()] + shown + gold[last.end() :]
    return "I am not sure about this one."


def perturb_json(gold: Any, rng: random.Random) -> Any:
    if isinstance(gold, dict) and gold:
        mapping = cast(dict[str, Any], gold)
        key = rng.choice(sorted(mapping))
        out = dict(mapping)
        value = mapping[key]
        if isinstance(value, bool):
            out[key] = not value
        elif isinstance(value, int | float):
            out[key] = value + rng.choice([1, 2, 5, -1])
        elif isinstance(value, str):
            out[key] = value[::-1] if len(value) > 1 else value + "x"
        else:
            out[key] = perturb_json(value, rng)
        return out
    if isinstance(gold, list) and gold:
        items = list(cast(list[Any], gold))
        items[0] = perturb_json(items[0], rng)
        return items
    if isinstance(gold, int | float) and not isinstance(gold, bool):
        return gold + 1
    if isinstance(gold, str):
        return gold + "?"
    return None


def _gold_calls(gold: str) -> list[dict[str, Any]] | None:
    try:
        parsed = json.loads(gold)
    except (json.JSONDecodeError, TypeError):
        return None
    if isinstance(parsed, dict) and "name" in parsed:
        return [cast(dict[str, Any], parsed)]
    if isinstance(parsed, list) and all(
        isinstance(c, dict) and "name" in c for c in cast(list[Any], parsed)
    ):
        return cast(list[dict[str, Any]], parsed)
    return None


def _call_id(item: str, index: int) -> str:
    return "call_" + hashlib.sha256(f"{item}:{index}".encode()).hexdigest()[:20]


def _choose_tools(req: CanonicalRequest) -> list[ToolSpec]:
    choice = req.params.tool_choice
    if choice is not None and choice.mode == "tool":
        return [t for t in req.tools if t.name == choice.name][:1]
    text = _last_user_text(req).lower()
    named = [t for t in req.tools if t.name.lower() in text]
    chosen = named or req.tools[:1]
    if req.params.parallel_tool_calls is False:
        chosen = chosen[:1]
    return chosen


def _filler(rng: random.Random, tokens: int) -> str:
    words = [rng.choice(_WORDS) for _ in range(max(1, int(tokens * 0.8)))]
    return " ".join(words).capitalize() + "."


def make_logprobs(
    text: str, correct: bool | None, signal: float, rng: random.Random
) -> list[TokenLogprob]:
    """Synthetic log-probabilities that are higher for right answers, which the logprob verifier learns."""
    mean = -0.05 if correct else (-signal if correct is False else -0.3)
    out: list[TokenLogprob] = []
    for word in text.split() or [text]:
        lp = min(0.0, rng.gauss(mean, 0.15))
        out.append(TokenLogprob(token=word, logprob=lp, top=[TopLogprob(token=word, logprob=lp)]))
    return out


# The two verdicts that a finish check offers in its prompt, by whether work is left.
FINISH_VERDICTS = ("[[DONE]]", "[[UNFINISHED]]")


def decide(
    req: CanonicalRequest,
    model: str,
    prof: FakeModelProfile,
    meta: dict[str, str],
    seed: int,
    max_output_tokens: int | None = None,
) -> FakeAnswer:
    task = meta.get("eval_task") or infer_task(req)
    item = _item_key(req, meta)
    repeat = meta.get("eval_repeat", "0")
    rng = random.Random(derive_seed(seed, model, item, repeat, "content"))
    gold = meta.get("eval_gold")
    choices = [c for c in meta.get("eval_choices", "").split("|") if c]
    answer = FakeAnswer()
    last_is_tool_result = bool(req.messages) and req.messages[-1].role == "tool"

    if task == "judge" and gold is not None:
        bias = stable_unit(seed, model, item, repeat, "bias") < prof.judge.first_position_bias
        right = stable_unit(seed, model, item, repeat, "judge") < prof.judge.accuracy
        options = choices or ["A", "B"]
        first = options[0]
        if bias:
            verdict = first
        elif right:
            verdict = gold
        else:
            verdict = next((o for o in options if o != gold), gold)
        answer.text, answer.correct = verdict, verdict == gold
    elif gold is not None:
        correct = stable_unit(seed, model, item, repeat, "skill") < prof.skill(task)
        answer.correct = correct
        calls = _gold_calls(gold) if req.tools else None
        fmt = req.params.response_format
        if calls is not None:
            if not correct:
                calls = [dict(c) for c in calls]
                names = [t.name for t in req.tools if t.name != calls[0]["name"]]
                if names and rng.random() < 0.5:
                    calls[0]["name"] = rng.choice(names)
                else:
                    calls[0]["arguments"] = perturb_json(calls[0].get("arguments", {}), rng)
            answer.tool_calls = [
                ToolCall(
                    id=_call_id(item, i),
                    name=str(c["name"]),
                    arguments=json.dumps(c.get("arguments", {}), sort_keys=True),
                )
                for i, c in enumerate(calls)
            ]
            answer.finish_reason = "tool_calls"
        elif fmt is not None and fmt.type != "text":
            try:
                value: Any = json.loads(gold)
                answer.text = json.dumps(
                    value if correct else perturb_json(value, rng), sort_keys=True
                )
            except json.JSONDecodeError:
                answer.text = json.dumps(
                    {"answer": gold if correct else perturb_text(gold, rng, choices)}
                )
        else:
            answer.text = gold if correct else perturb_text(gold, rng, choices)
    elif req.messages and all(m in req.messages[-1].text() for m in FINISH_VERDICTS):
        left = stable_unit(seed, model, item, repeat, "finish") < prof.judge.unfinished_rate
        answer.text = FINISH_VERDICTS[left]
    elif (
        req.tools
        and not last_is_tool_result
        and (req.params.tool_choice is None or req.params.tool_choice.mode != "none")
    ):
        chosen = _choose_tools(req)
        answer.tool_calls = [
            ToolCall(
                id=_call_id(item, i),
                name=t.name,
                arguments=json.dumps(schema_instance(t.parameters, rng), sort_keys=True),
            )
            for i, t in enumerate(chosen)
        ]
        answer.finish_reason = "tool_calls"
    else:
        fmt = req.params.response_format
        if fmt is not None and fmt.type == "json_schema" and fmt.json_schema is not None:
            answer.text = json.dumps(schema_instance(fmt.json_schema, rng), sort_keys=True)
        elif fmt is not None and fmt.type == "json_object":
            answer.text = json.dumps({"answer": _filler(rng, 8)}, sort_keys=True)
        else:
            target = max(1, int(rng.gauss(prof.verbosity.mean_tokens, prof.verbosity.sd_tokens)))
            prefix = "Based on the tool results, " if last_is_tool_result else ""
            answer.text = prefix + _filler(rng, target)

    fmt = req.params.response_format
    broken = stable_unit(seed, model, item, repeat, "json") < prof.json_error_rate
    if answer.text and fmt is not None and fmt.type != "text" and broken:
        answer.text = answer.text[: max(1, len(answer.text) // 2)]
        if answer.correct:
            answer.correct = False

    if prof.reasoning and req.params.reasoning is not None:
        answer.reasoning = "Let me work through this step by step before answering."
        answer.signature = "fakesig_" + hashlib.sha256(f"{model}:{item}".encode()).hexdigest()[:24]

    limit = max_output_tokens if max_output_tokens is not None else req.params.max_output_tokens
    _apply_limits(req, answer, limit)
    if req.params.logprobs_requested or req.params.logprobs is not None:
        answer.logprobs = make_logprobs(
            answer.text or "x", answer.correct, prof.logprob_signal, rng
        )
    return answer


def _apply_limits(req: CanonicalRequest, answer: FakeAnswer, limit: int | None) -> None:
    for stop in req.params.stop:
        if stop and stop in answer.text:
            answer.text = answer.text[: answer.text.index(stop)]
            answer.finish_reason = "stop"
            answer.stop_sequence = stop
    if limit is not None and not answer.tool_calls and estimate_tokens(answer.text) > limit:
        answer.text = answer.text[: limit * 4]
        answer.finish_reason = "length"
