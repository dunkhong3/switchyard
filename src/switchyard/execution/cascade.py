"""Running a cascade, which tries a cheap step, verifies its answer and escalates only when it must (design section 7.7).

Each step is called through the same plan runner as any request, so its
retries, fallbacks and breakers apply, and every attempt it makes records
its step number. Its answer is scored by the step's verifiers, and the
cascade stops at the first answer whose score reaches the step's threshold,
or at the last step. Escalations reserve one step at a time against the
request's cost cap, and when the next step's worst case does not fit, the
best answer so far is returned with `budget_cascade_cut` (design section
11.2). Escalated steps send the original request without the rejected
answer, which keeps the prompt-cache prefix intact and avoids anchoring.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from switchyard.core.config import EscalationConfig
from switchyard.core.types import CanonicalRequest, CanonicalResponse
from switchyard.execution import costing
from switchyard.execution.attempts import RunCtx, attempt_complete, run_plan
from switchyard.execution.plan import Target
from switchyard.execution.verifiers import (
    LogprobCalibration,
    Signal,
    combine,
    logprob,
    schema,
    tool_call,
    trouble,
    unit_tests,
)
from switchyard.routing.engine import CascadeStep

BUDGET_CUT = "budget_cascade_cut"


@dataclass
class StepOutcome:
    step: int
    model: str
    score: float
    threshold: float
    accepted: bool
    signals: list[Signal] = field(default_factory=lambda: list[Signal]())

    def as_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "model": self.model,
            "score": round(self.score, 4),
            "threshold": self.threshold,
            "accepted": self.accepted,
            "signals": [
                {
                    "verifier": s.verifier,
                    "score": round(s.score, 4),
                    "passed": s.passed,
                    **s.details,
                }
                for s in self.signals
            ],
        }


@dataclass
class CascadeResult:
    response: CanonicalResponse
    target: Target
    outcomes: list[StepOutcome]
    degraded: str | None = None


def worst_case_nusd(ctx: RunCtx, target: Target) -> int:
    """A step's most expensive outcome, with every prompt token uncached and the full output limit."""
    return costing.worst_case_nusd(ctx.gw, ctx.req, ctx.app, ctx.prompt_tokens, target)


def step_request(req: CanonicalRequest, step: CascadeStep, target: Target) -> CanonicalRequest:
    """The request a step sends, which asks for log-probabilities when its verifier reads them."""
    if "logprob" in step.verifiers and target.entry.capabilities.logprobs:
        params = req.params.model_copy(update={"logprobs_requested": True})
        return req.model_copy(update={"params": params})
    return req


def signals_for(
    step: CascadeStep,
    req: CanonicalRequest,
    resp: CanonicalResponse,
    task: str,
    calibration: LogprobCalibration,
    escalation: EscalationConfig | None = None,
) -> list[Signal]:
    out: list[Signal | None] = []
    for name in step.verifiers:
        if name == "schema":
            out.append(schema(req, resp))
        elif name == "tool_call":
            out.append(tool_call(req, resp))
        elif name == "logprob":
            out.append(logprob(resp, step.model, task, calibration))
        elif name == "unit_tests":
            out.append(unit_tests(req, resp))
    # A structural check runs on every step that can be checked, named or not,
    # because broken JSON or an invented tool is never an acceptable answer.
    if "schema" not in step.verifiers:
        out.append(schema(req, resp))
    if "tool_call" not in step.verifiers:
        out.append(tool_call(req, resp))
    # An agent's step is also checked for the trouble that moves a session to the strong
    # model, so a cheap step in a struggling session escalates (design section 7.11).
    out.append(trouble(req, resp, escalation or EscalationConfig()))
    return [s for s in out if s is not None]


async def run_cascade(
    ctx: RunCtx,
    steps: Sequence[tuple[CascadeStep, list[Target]]],
    *,
    task: str,
    budget_nusd: int | None,
    calibration: LogprobCalibration,
) -> CascadeResult:
    original = ctx.req
    best: tuple[float, CanonicalResponse, Target, int] | None = None
    outcomes: list[StepOutcome] = []
    degraded: str | None = None
    for k, (step, targets) in enumerate(steps):
        if not targets:
            continue
        spent = sum(a.cost_nusd or 0 for a in ctx.attempts)
        if (
            k > 0
            and budget_nusd is not None
            and spent + worst_case_nusd(ctx, targets[0]) > budget_nusd
        ):
            degraded = BUDGET_CUT
            break
        if outcomes:
            # The previous step's answer fell short, so this step is an escalation from it.
            ctx.gw.metrics.cascade_escalations_total.labels(task, outcomes[-1].model).inc()
        first_attempt = len(ctx.attempts)
        ctx.req = step_request(original, step, targets[0])
        try:
            response, target = await run_plan(ctx, targets, attempt_complete)
        finally:
            ctx.req = original
        for attempt in ctx.attempts[first_attempt:]:
            attempt.step = k
        signals = signals_for(step, original, response, task, calibration, ctx.app.escalation)
        score = combine(signals)
        last = k == len(steps) - 1
        accepted = score >= step.threshold or last
        outcomes.append(StepOutcome(k, step.model, score, step.threshold, accepted, signals))
        if best is None or score > best[0]:
            best = (score, response, target, len(outcomes) - 1)
        if accepted:
            return CascadeResult(response, target, outcomes)
    if best is None:
        raise RuntimeError("the cascade has no step with a backend")
    outcomes[best[3]].accepted = True
    return CascadeResult(best[1], best[2], outcomes, degraded)
