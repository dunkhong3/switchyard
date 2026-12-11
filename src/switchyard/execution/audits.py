"""Judge audits of a sample of live answers (design section 14.8).

A share of answers, `evals.judge_audit_rate` and 2% by default, is graded by
the judge model with the single-answer rubric after it has gone out, so no
request waits for it, and the grade becomes a label with the source 'judge'.
Which requests are sampled depends only on the request ID and the seed, so a
replay samples the same ones. Private apps and private requests are never
audited, and neither is the `eval` app, whose answers its eval scores. The judge's spend is capped for each UTC day at
`evals.judge_audit_daily_usd`, and only one audit runs at a time, so a burst
of sampled requests can pass the cap by one audit's cost at most. A reply
without a grade in the rubric's form is logged and becomes no label.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from switchyard.core.clock import Deadline
from switchyard.core.config import AppConfig
from switchyard.core.judging import grade, judge_context, rubric
from switchyard.core.rng import request_rng
from switchyard.core.types import (
    CanonicalRequest,
    CanonicalResponse,
    GenerationParams,
    Message,
    ReasoningConfig,
    TextPart,
)
from switchyard.cost.money import usd_to_nusd
from switchyard.execution.attempts import RunCtx, attempt_complete, run_plan
from switchyard.execution.feedback import AuditBudget, record
from switchyard.execution.gateway import Gateway
from switchyard.execution.plan import EVAL_APP, targets_for

JUDGE_APP = "default"
TIMEOUT_S = 120.0
# Current judge models think by default, which used up all 200 tokens a judge once had before
# its grade, so the judge's thinking is switched off, and it writes its reasons before its
# grade, which for an agent's step ran past 200 tokens too, so it may write this many, which
# is also what the label tool reserves for each grade with the spend guard.
JUDGE_MAX_OUTPUT_TOKENS = 1024
# Grades of 7 and above accept the answer, 4 and below reject it, and the rest are partial.
ACCEPT_AT = 7
REJECT_AT = 4
Ask = Callable[[Gateway, str], Awaitable[tuple[str, int]]]


def sampled(request_id: str, seed: int, rate: float) -> bool:
    """Whether a request falls in the audited share, the same way every time."""
    if rate <= 0.0:
        return False
    digest = hashlib.sha256(f"{seed}:{request_id}:audit".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < rate


def eligible(req: CanonicalRequest, app: AppConfig) -> bool:
    """Whether an answer may be audited, which no private answer and no eval answer may be.

    An eval's answers are scored by the eval itself, and an audit of one would be a
    paid judge call outside the spend guard that every eval call goes through.
    """
    return req.app != EVAL_APP and "private" not in (app.sensitivity, req.controls.sensitivity)


def label_for(value: int) -> str:
    return "accept" if value >= ACCEPT_AT else "reject" if value <= REJECT_AT else "partial"


async def ask_judge(gw: Gateway, prompt: str) -> tuple[str, int]:
    """The judge model's reply to a prompt, and what it cost in nanodollars."""
    model = gw.config.evals.judge.model
    req = CanonicalRequest(
        request_id=gw.ids.new(),
        received_at=datetime.now(UTC),
        app=JUDGE_APP,
        key_id="judge",
        inbound="openai_chat",
        requested_model=model,
        messages=[Message(role="user", parts=[TextPart(text=prompt)])],
        params=GenerationParams(
            max_output_tokens=JUDGE_MAX_OUTPUT_TOKENS,
            temperature=0.0,
            reasoning=ReasoningConfig(kind="disabled"),
        ),
    )
    ctx = RunCtx(
        gw=gw,
        req=req,
        app=gw.app_settings(JUDGE_APP),
        deadline=Deadline.after(gw.clock, TIMEOUT_S),
        rng=request_rng(req.request_id, gw.config.seed),
        prompt_tokens=gw.tokens.raw_count(model, req),
    )
    response, _ = await run_plan(ctx, targets_for(gw, model), attempt_complete)
    return response.message.text(), sum(a.cost_nusd or 0 for a in ctx.attempts)


async def audit(
    gw: Gateway, req: CanonicalRequest, response: CanonicalResponse, ask: Ask | None = None
) -> dict[str, Any] | None:
    """Grade one answer within today's cap and store the label, or return None."""
    cfg = gw.config.evals
    today = gw.clock.now().astimezone(UTC).date()
    budget: AuditBudget = gw.audit_budget
    if not budget.allows(today, usd_to_nusd(Decimal(repr(cfg.judge_audit_daily_usd)))):
        return None
    question = next((m.text() for m in reversed(req.messages) if m.role == "user"), "")
    version = f"rubric_{cfg.judge.rubric_version}"
    # 'rubric_v1' reads only the last user message, 'rubric_v2' the whole request, and
    # 'rubric_v3' also the tools it offered and the format it asked for.
    prompt = rubric(version).format(
        question=question, context=judge_context(req, version), answer=response.message.text()
    )
    budget.running = True
    try:
        text, cost = await (ask or ask_judge)(gw, prompt)
    finally:
        budget.running = False
    budget.spent_nusd += cost
    value = grade(text)
    if value is None:
        gw.log.warning("audit.no_grade", request_id=req.request_id)
        return None
    return await record(
        gw,
        request_id=req.request_id,
        source="judge",
        label=label_for(value),
        score=value / 10.0,
        reason=version,
    )


def maybe_audit(
    gw: Gateway, req: CanonicalRequest, app: AppConfig, response: CanonicalResponse
) -> None:
    """Start an audit in the background when the request is sampled and may be audited."""
    if not (
        eligible(req, app)
        and sampled(req.request_id, gw.config.seed, gw.config.evals.judge_audit_rate)
    ):
        return

    async def run() -> None:
        try:
            await audit(gw, req, response)
        except (
            Exception
        ) as exc:  # an audit only informs learning, so a failure is logged and dropped
            gw.log.warning("audit.failed", request_id=req.request_id, error=type(exc).__name__)

    task = asyncio.create_task(run())
    gw.background.add(task)
    task.add_done_callback(gw.background.discard)
