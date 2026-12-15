"""Verifiers, which judge a cheap step's answer so a cascade knows whether to escalate (design section 7.7).

`schema` and `tool_call` check structure and need no model, and a failure of
either scores 0 and always escalates. `trouble` fails a step of an agent
session that is struggling, by the same signals that move a session to the
strong model, and it always escalates too (design section 7.11). `logprob` turns the answer's token
log-probabilities into a probability of being right, which a calibration
fitted on the eval matrix makes honest per model and task. The
`self_consistency` and `verifier_model` checks make extra calls, so they
are given a function that sends a request, and `unit_tests` runs tests that
travel with an eval request, in the Docker sandbox only. The score of a step
combines the signals it has, and a hard failure always wins.
"""

from __future__ import annotations

import json
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import jsonschema

from switchyard.core.config import EscalationConfig
from switchyard.core.toolargs import read_tool_arguments
from switchyard.core.types import CanonicalRequest, CanonicalResponse
from switchyard.execution.sandbox import docker_missing, extract_code, run_in_sandbox
from switchyard.routing import escalation

HARD = frozenset({"schema", "tool_call", "trouble", "unit_tests"})
Ask = Callable[[CanonicalRequest], Awaitable[CanonicalResponse]]


@dataclass(frozen=True)
class Signal:
    verifier: str
    score: float
    passed: bool | None = None
    details: dict[str, Any] = field(default_factory=lambda: dict[str, Any]())


def _schema_of(req: CanonicalRequest) -> dict[str, Any] | None:
    fmt = req.params.response_format
    if fmt is None or fmt.type == "text":
        return None
    return fmt.json_schema or {"type": "object"}


def schema(req: CanonicalRequest, resp: CanonicalResponse) -> Signal | None:
    """Whether the answer parses as JSON and fits the requested schema."""
    wanted = _schema_of(req)
    if wanted is None:
        return None
    text = resp.message.text().strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        value: Any = json.loads(text)
        jsonschema.validate(value, wanted)
    except (json.JSONDecodeError, jsonschema.ValidationError, jsonschema.SchemaError) as exc:
        return Signal("schema", 0.0, False, {"error": type(exc).__name__})
    return Signal("schema", 1.0, True)


def tool_call(req: CanonicalRequest, resp: CanonicalResponse) -> Signal | None:
    """Whether every tool call names a tool the request offered, with arguments that fit its schema."""
    if not req.tools:
        return None
    if not resp.message.tool_calls:
        return None
    tools = {t.name: t for t in req.tools}
    for call in resp.message.tool_calls:
        tool = tools.get(call.name)
        if tool is None:
            return Signal("tool_call", 0.0, False, {"error": "unknown_tool", "name": call.name})
        args, _ = read_tool_arguments(call.arguments)
        if args is None:
            return Signal(
                "tool_call", 0.0, False, {"error": "unparseable_arguments", "name": call.name}
            )
        try:
            jsonschema.validate(args, tool.parameters)
        except (jsonschema.ValidationError, jsonschema.SchemaError) as exc:
            return Signal("tool_call", 0.0, False, {"error": type(exc).__name__, "name": call.name})
    return Signal("tool_call", 1.0, True)


def trouble(req: CanonicalRequest, resp: CanonicalResponse, cfg: EscalationConfig) -> Signal | None:
    """Whether a step's answer comes from an agent session in trouble, which a cascade should
    not leave to its cheap model (design section 7.11).

    It fails when the answer makes a tool call that the conversation already
    made with the same arguments, when the newest tool results, which this
    step read, report an error, or when the conversation's trouble reaches
    the app's escalation thresholds. It runs only on a request with tools.
    """
    if not req.tools:
        return None
    if escalation.repeats_earlier_call(req, resp.message.tool_calls):
        return Signal("trouble", 0.0, False, {"error": "repeated_call"})
    if escalation.latest_tool_errors(req):
        return Signal("trouble", 0.0, False, {"error": "tool_error"})
    why = escalation.reasons(escalation.trouble(req), cfg)
    if why:
        return Signal("trouble", 0.0, False, {"error": "session_trouble", "reasons": why})
    return Signal("trouble", 1.0, True)


@dataclass(frozen=True)
class LogprobCalibration:
    """Isotonic maps from mean token log-probability to the chance of being right, per model and task."""

    maps: dict[str, tuple[list[float], list[float]]] = field(
        default_factory=lambda: dict[str, tuple[list[float], list[float]]]()
    )

    def probability(self, model: str, task: str, mean_logprob: float) -> float:
        found = self.maps.get(f"{model}/{task}") or self.maps.get(f"{model}/*")
        if found is None:
            # Before calibration, a smooth guess that falls from about 0.95 at a
            # mean of zero to about 0.05 at -1.
            return 1.0 / (1.0 + math.exp(-(6.0 * mean_logprob + 3.0)))
        xs, ys = found
        if mean_logprob <= xs[0]:
            return ys[0]
        if mean_logprob >= xs[-1]:
            return ys[-1]
        for i in range(1, len(xs)):
            if mean_logprob <= xs[i]:
                span = xs[i] - xs[i - 1]
                t = 0.0 if span == 0 else (mean_logprob - xs[i - 1]) / span
                return ys[i - 1] + t * (ys[i] - ys[i - 1])
        return ys[-1]

    def to_json(self) -> str:
        return json.dumps(self.maps, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> LogprobCalibration:
        raw = cast(dict[str, list[list[float]]], json.loads(text))
        return cls({k: (list(v[0]), list(v[1])) for k, v in raw.items()})


def mean_logprob(resp: CanonicalResponse) -> float | None:
    if not resp.logprobs:
        return None
    return sum(t.logprob for t in resp.logprobs) / len(resp.logprobs)


def logprob(
    resp: CanonicalResponse, model: str, task: str, calibration: LogprobCalibration
) -> Signal | None:
    mean = mean_logprob(resp)
    if mean is None:
        return None
    lowest = min(t.logprob for t in resp.logprobs or [])
    p = calibration.probability(model, task, mean)
    return Signal("logprob", p, None, {"mean": round(mean, 4), "min": round(lowest, 4)})


def normalize_answer(text: str) -> str:
    return " ".join(text.lower().split()).strip(" .!")


async def self_consistency(req: CanonicalRequest, ask: Ask, samples: int = 3) -> Signal:
    """Agreement of several samples at temperature 0.7 after normalization, for short answers."""
    params = req.params.model_copy(update={"temperature": 0.7})
    answers = [
        normalize_answer((await ask(req.model_copy(update={"params": params}))).message.text())
        for _ in range(samples)
    ]
    top = max(answers.count(a) for a in set(answers))
    return Signal("self_consistency", top / samples, None, {"answers": len(set(answers))})


VERIFIER_PROMPT = "Is this answer correct and complete? Reply yes or no.\n\nQuestion:\n{question}\n\nAnswer:\n{answer}"


async def verifier_model(req: CanonicalRequest, resp: CanonicalResponse, ask: Ask) -> Signal:
    """A small model's probability of 'yes' when asked whether the answer is right, as in AutoMix."""
    from switchyard.core.types import GenerationParams, Message, TextPart

    question = next((m.text() for m in reversed(req.messages) if m.role == "user"), "")
    prompt = VERIFIER_PROMPT.format(question=question[:4000], answer=resp.message.text()[:4000])
    check = req.model_copy(
        update={
            "messages": [Message(role="user", parts=[TextPart(text=prompt)])],
            "tools": [],
            "params": GenerationParams(
                max_output_tokens=4, temperature=0.0, logprobs=1, logprobs_requested=True
            ),
        }
    )
    answer = await ask(check)
    text = normalize_answer(answer.message.text())
    first = answer.logprobs[0] if answer.logprobs else None
    if first is not None and normalize_answer(first.token) in ("yes", "no"):
        p_first = math.exp(first.logprob)
        p_yes = p_first if normalize_answer(first.token) == "yes" else 1.0 - p_first
    else:
        p_yes = 1.0 if text.startswith("yes") else 0.0
    return Signal("verifier_model", p_yes, None, {"reply": text[:20]})


def unit_tests(req: CanonicalRequest, resp: CanonicalResponse) -> Signal | None:
    """Tests that came with an eval request, run only in the sandbox."""
    tests = req.metadata.get("eval_tests")
    if not tests:
        return None
    missing = docker_missing()
    if missing is not None:
        return Signal("unit_tests", 0.0, None, {"skipped": missing})
    passed, _ = run_in_sandbox(extract_code(resp.message.text()) + "\n" + tests)
    return Signal("unit_tests", 1.0 if passed else 0.0, passed)


def combine(signals: Sequence[Signal], weights: Mapping[str, float] | None = None) -> float:
    """The step's score, which is zero after any hard failure and otherwise a weighted mean of the signals,
    or one when the step had nothing to check."""
    if any(s.verifier in HARD and s.passed is False for s in signals):
        return 0.0
    soft = [s for s in signals if s.verifier not in HARD]
    if not soft:
        return 1.0
    weights = weights or {}
    total = sum(weights.get(s.verifier, 1.0) for s in soft)
    return sum(weights.get(s.verifier, 1.0) * s.score for s in soft) / total
