"""Checking that an agent's work is done before a cheap model ends its session (design section 7.11).

A session ends when the model answers a request that offers tools without
calling one. When an app turns the finish check on, a second model then reads
the whole conversation with that answer, and says whether everything the
agent was asked to do has been done. When something is missing, the router
moves the session to the strong model, which answers the request instead and
keeps the session, so the client gets its next step rather than an end that
came too early.

The check is part of the request it checks, so its call counts against the
same budgets and is recorded among the request's attempts. It can only stop
an answer by finding something undone. When the check fails, gives no verdict
or may not see the session's data, the answer goes out as it would have
without it, because a session must not break on a safeguard.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from switchyard.core.config import AppConfig, FinishCheckConfig
from switchyard.core.errors import GatewayError, InvalidUpstreamRequest, UpstreamError
from switchyard.core.finishing import finish_prompt, finished
from switchyard.core.types import (
    CanonicalRequest,
    CanonicalResponse,
    GenerationParams,
    Message,
    ReasoningConfig,
    TextPart,
)
from switchyard.execution.attempts import RunCtx, attempt_complete, run_plan
from switchyard.execution.plan import Target
from switchyard.execution.routing import Routed

VERIFIER = "finish_check"
# The steps of a checked request's attempts, which are the first answer, its check and the
# strong model's answer when the check stops the first.
CHECK_STEP = 1
STRONG_STEP = 2


@dataclass(frozen=True)
class Verdict:
    """What the check said of one answer, where `done` is None when it could not say."""

    model: str
    rubric: str
    done: bool | None
    cost_nusd: int = 0
    # Why there is no verdict, or why none had to be asked for.
    why: str | None = None
    reply: str = ""
    # Whether the model could not be asked at all, which says nothing about the check.
    failed: bool = False
    # What the provider said when it was reached and refused this one request.
    refused: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """The verdict without the reply, which quotes the conversation."""
        said = {True: "done", False: "unfinished", None: None}[self.done]
        return {
            "model": self.model,
            "rubric": self.rubric,
            "verdict": said,
            "cost_usd": self.cost_nusd / 1e9,
            **({"why": self.why} if self.why else {}),
        }


def check_for(app: AppConfig, req: CanonicalRequest, routed: Routed) -> FinishCheckConfig | None:
    """The check that a request's answer has to pass before it may end the session, or None when
    the app has none, no tool was offered, or the strong model has the session already."""
    cfg = app.escalation
    if not cfg.enabled or cfg.finish_check is None or not req.tools:
        return None
    if routed.decision is None or routed.steps or routed.decision.model == cfg.model:
        # A pinned request asked for its model, and a cascade checks its steps itself.
        return None
    moved = routed.trace.get("escalation") or {}
    return None if moved.get("applied") else cfg.finish_check


def check_request(req: CanonicalRequest, check: FinishCheckConfig, answer: str) -> CanonicalRequest:
    """The call that asks the checking model about an answer, under the checked request's ID."""
    reasoning = (
        ReasoningConfig(kind="effort", effort=check.effort)
        if check.effort is not None
        else ReasoningConfig(kind="disabled")
    )
    return CanonicalRequest(
        request_id=req.request_id,
        received_at=req.received_at,
        app=req.app,
        key_id=req.key_id,
        inbound="openai_chat",
        requested_model=check.model,
        messages=[
            Message(role="user", parts=[TextPart(text=finish_prompt(req, answer, check.rubric))])
        ],
        params=GenerationParams(
            max_output_tokens=check.max_output_tokens,
            # A model that thinks chooses its own temperature.
            temperature=0.0 if check.effort is None else None,
            reasoning=reasoning,
        ),
    )


async def check_finish(
    ctx: RunCtx, check: FinishCheckConfig, targets: Sequence[Target], response: CanonicalResponse
) -> Verdict:
    """Ask whether the work is done, now that a model wants to end the session with `response`."""
    answer = response.message.text()
    if not answer.strip():
        # An answer that calls no tool and says nothing cannot be the end of any work.
        return Verdict(check.model, check.rubric, False, why="the answer is empty")
    if not targets:
        return Verdict(check.model, check.rubric, None, why="no backend may read the session")
    gw, original, tokens = ctx.gw, ctx.req, ctx.prompt_tokens
    first = len(ctx.attempts)
    ctx.req = check_request(original, check, answer)
    ctx.prompt_tokens = gw.tokens.raw_count(check.model, ctx.req)
    why: str | None = None
    refused: str | None = None
    reply, failed = "", False
    try:
        said, _ = await run_plan(ctx, list(targets), attempt_complete)
        reply = said.message.text()
    except (GatewayError, UpstreamError) as exc:
        why, failed = f"the check failed with {type(exc).__name__}", True
        if isinstance(exc, InvalidUpstreamRequest):
            refused = exc.message
    finally:
        ctx.req, ctx.prompt_tokens = original, tokens
        for attempt in ctx.attempts[first:]:
            attempt.step = CHECK_STEP
    done = finished(reply)
    if done is None:
        why = why or "the reply held no verdict"
        gw.log.warning("finish_check.no_verdict", request_id=original.request_id, why=why)
    cost = sum(a.cost_nusd or 0 for a in ctx.attempts[first:])
    return Verdict(check.model, check.rubric, done, cost, why, reply, failed, refused)
