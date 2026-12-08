"""Compacting a session's history in the background, with the configured compactor model (design section 9.3).

When a session's growth predicts that its history will cross the
compaction threshold within two turns, the summaries are made after the
answer has gone out, so no request waits for them, and the next request
that needs fitting finds its checkpoints ready. The compactor reads the
session's history, so it runs only on backends that may take the session's
data, which for a private session means a local one, and not at all when
there are none (design section 16.3).
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from datetime import UTC, datetime

from switchyard.context.compaction import PROMPT, compact, render, will_cross
from switchyard.core.clock import Deadline
from switchyard.core.rng import request_rng
from switchyard.core.types import CanonicalRequest, GenerationParams, Message, TextPart
from switchyard.execution.attempts import RunCtx, attempt_complete, run_plan
from switchyard.execution.caching import SessionView
from switchyard.execution.gateway import Gateway
from switchyard.execution.plan import Target, permitted, targets_for

COMPACTOR_APP = "default"
TIMEOUT_S = 120.0


async def summarize(gw: Gateway, span: Sequence[Message], targets: list[Target]) -> str:
    cfg = gw.config.context.compaction
    text = PROMPT.format(limit=cfg.summary_tokens, conversation=render(span))
    req = CanonicalRequest(
        request_id=gw.ids.new(),
        received_at=datetime.now(UTC),
        app=COMPACTOR_APP,
        key_id="compactor",
        inbound="openai_chat",
        requested_model=cfg.compactor_model,
        messages=[Message(role="user", parts=[TextPart(text=text)])],
        params=GenerationParams(max_output_tokens=cfg.summary_tokens, temperature=0.0),
    )
    ctx = RunCtx(
        gw=gw,
        req=req,
        app=gw.app_settings(COMPACTOR_APP),
        deadline=Deadline.after(gw.clock, TIMEOUT_S),
        rng=request_rng(req.request_id, gw.config.seed),
        prompt_tokens=gw.tokens.raw_count(cfg.compactor_model, req),
    )
    response, _ = await run_plan(ctx, targets, attempt_complete)
    return response.message.text()


def maybe_compact(
    gw: Gateway,
    req: CanonicalRequest,
    view: SessionView,
    windows: Sequence[int],
    sensitivity: str,
    allowed_providers: Sequence[str] | None,
) -> asyncio.Task[None] | None:
    """Start compaction in the background when the session will soon cross its threshold."""
    cfg = gw.config.context
    if not windows or not view.tokens:
        return None
    threshold = cfg.compaction.compact_at * min(windows)
    if not will_cross(view.tokens, threshold):
        return None
    model = cfg.compaction.compactor_model
    targets = permitted(targets_for(gw, model), sensitivity, allowed_providers)
    if not targets:
        gw.log.info("compaction.skipped", session=view.session.key, sensitivity=sensitivity)
        return None

    async def run() -> None:
        counter = gw.tokens.counter(cfg.compaction.compactor_model)
        try:
            await compact(
                view.session.key,
                req.messages,
                gw.compactions,
                lambda span: summarize(gw, span, targets),
                window=min(windows),
                count_text=counter.count_text,
                compact_at=cfg.compaction.compact_at,
                chunk_tokens=cfg.compaction.chunk_tokens,
                keep_recent_turns=cfg.keep_recent_turns,
            )
        except (
            Exception
        ) as exc:  # compaction is an optimization, so a failure is logged and dropped
            gw.log.warning("compaction.failed", session=view.session.key, error=type(exc).__name__)

    task = asyncio.get_running_loop().create_task(run(), name="compaction")
    gw.background.add(task)
    task.add_done_callback(gw.background.discard)
    return task
