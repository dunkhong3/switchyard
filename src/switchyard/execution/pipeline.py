"""The request pipeline, from a canonical request to an answer, a ledger row and metrics.

Every request is first checked for personal data, which raises it to private
unless its app opts out (design section 16.3), and then passes the guards,
which are admission control, size limits, the client's rate limits and the
loop guard (design sections 12.4, 12.5 and 12.8). Its plan then runs through `execution.attempts` under one
deadline. Every request leaves exactly one ledger row, whatever happened to
it, and errors leave as the typed gateway errors the API layer turns into
HTTP responses.
"""

from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from switchyard.cache.responses import SemanticEntry, exact_key, repeatable, semantic_scope
from switchyard.context.tokenizers import HeuristicCounter
from switchyard.core.clock import Deadline, utc_iso
from switchyard.core.config import AppConfig, FinishCheckConfig
from switchyard.core.errors import (
    ApprovalRequired,
    BudgetExhausted,
    ClientRateLimited,
    ContextLengthExceeded,
    ContextTooLong,
    GatewayError,
    LeaseExhausted,
    LoopDetected,
    ModelNotAllowed,
    NoFeasibleModel,
    UpstreamError,
    UpstreamFailed,
    UpstreamTimedOut,
    UpstreamTimeout,
)
from switchyard.core.rng import request_rng
from switchyard.core.types import (
    CanonicalRequest,
    CanonicalResponse,
    Finish,
    ReasoningDelta,
    ReasoningPart,
    StreamError,
    StreamEvent,
    StreamStart,
    TextDelta,
    ToolCallDelta,
    UsageEvent,
)
from switchyard.cost.money import format_usd
from switchyard.execution import spans
from switchyard.execution.accumulate import StreamAccumulator
from switchyard.execution.attempts import (
    OpenStream,
    RunCtx,
    attempt_complete,
    attempt_open_stream,
    close_stream,
    run_plan,
    timeouts_for,
)
from switchyard.execution.audits import maybe_audit
from switchyard.execution.caching import record_sent
from switchyard.execution.cascade import CascadeResult, run_cascade
from switchyard.execution.compactor import maybe_compact
from switchyard.execution.costing import (
    attempt_summary,
    estimate_nusd,
    request_totals,
    settle_attempt,
    usd_or_none,
)
from switchyard.execution.feedback import infer_reject
from switchyard.execution.finish import (
    STRONG_STEP,
    VERIFIER,
    Verdict,
    check_finish,
    check_for,
)
from switchyard.execution.gateway import Gateway, Principal
from switchyard.execution.plan import (
    EVAL_APP,
    Target,
    fingerprint,
    permitted,
    request_turns,
    session_key,
    targets_for,
)
from switchyard.execution.records import attempt_row, payload_row, request_row
from switchyard.execution.routing import (
    Routed,
    asked,
    hold_escalation,
    request_sensitivity,
    transforms_allowed,
)
from switchyard.execution.routing import decide as route
from switchyard.governance.approvals import Approval, Subject
from switchyard.privacy.pii import personal_data
from switchyard.reliability.admission import check_size
from switchyard.reliability.ratelimit import ClientLimits
from switchyard.reliability.timeouts import next_within, request_deadline_s
from switchyard.routing.engine import policy_version
from switchyard.routing.features import prompt_family
from switchyard.routing.virtual import all_policies
from switchyard.telemetry.ledger.retention import app_payload_days


@dataclass
class Result:
    response: CanonicalResponse
    headers: dict[str, str]
    # The `switchyard` object that `include_trace` adds to the body (design section 5.4).
    switchyard: dict[str, Any] | None = None
    target: Target | None = None


@dataclass
class StreamHandle:
    headers: dict[str, str]
    model: str
    events: AsyncIterator[StreamEvent]
    response_id: str = ""
    origin_provider: str = "anthropic"


@dataclass
class _Run:
    ctx: RunCtx
    principal: Principal
    started: float
    limit_key: tuple[str, str]
    admitted: bool = False
    limited: bool = False
    finished: bool = False
    cost_nusd: int | None = None
    routed: Routed | None = None
    cascade: CascadeResult | None = None
    # What the finish check said of the answer that would have ended the session.
    finish: Verdict | None = None
    cache_info: dict[str, Any] | None = None
    semantic: tuple[str, str, Any] | None = None
    failed_trace: dict[str, Any] | None = field(default=None)
    # A one-off approval this request runs under, consumed when it succeeds (design section 11.3).
    approval_id: str | None = None
    approval_checked: bool = False


def reasoning_origin(target: Target) -> str:
    """The provider family that reasoning from this target counts as, for pass-back rules."""
    return "anthropic" if target.adapter.kind == "anthropic" else target.entry.provider_family


def _stamp_reasoning(response: CanonicalResponse, target: Target) -> CanonicalResponse:
    """Give every reasoning part one origin, so pass-back rules see the same thing in every path."""
    parts = [
        p.model_copy(
            update={"origin_provider": reasoning_origin(target), "origin_model": target.model}
        )
        if isinstance(p, ReasoningPart)
        else p
        for p in response.message.parts
    ]
    if parts == response.message.parts:
        return response
    return response.model_copy(
        update={"message": response.message.model_copy(update={"parts": parts})}
    )


_HEURISTIC = HeuristicCounter()


def _headers(
    req: CanonicalRequest, target: Target | None, routed: Routed | None = None
) -> dict[str, str]:
    headers = {"x-switchyard-request-id": req.request_id, "x-switchyard-cache": "miss"}
    if routed is not None:
        headers.update(routed.headers)
    if target is not None:
        headers["x-switchyard-model"] = target.model
        headers["x-switchyard-provider"] = target.provider_id
    return headers


def _gateway_error(exc: UpstreamError) -> GatewayError:
    if isinstance(exc, UpstreamTimeout):
        return UpstreamTimedOut(f"upstream timed out ({exc.phase})")
    if isinstance(exc, ContextLengthExceeded):
        # No fallback had a window that fits, so the request itself is too long.
        return ContextTooLong(exc.message)
    return UpstreamFailed(exc.message)


def _private_if_personal(gw: Gateway, req: CanonicalRequest, app: AppConfig) -> CanonicalRequest:
    """The request raised to private when it carries personal data and its app checks for it.

    The eval app is never checked, because its synthetic tasks plant email
    addresses and other identifiers on purpose, as judge audits skip it too.
    """
    if req.app == EVAL_APP or app.pii_action != "upgrade":
        return req
    if "private" in (app.sensitivity, req.controls.sensitivity):
        return req
    found = personal_data(req)
    if not found:
        return req
    gw.log.info("privacy.upgraded", app=req.app, request_id=req.request_id, kinds=sorted(found))
    gw.metrics.pii_upgrades_total.labels(req.app).inc()
    controls = req.controls.model_copy(update={"sensitivity": "private"})
    return req.model_copy(update={"controls": controls})


def _new_run(gw: Gateway, req: CanonicalRequest, principal: Principal) -> _Run:
    app = gw.app_settings(req.app)
    req = _private_if_personal(gw, req, app)
    pinned = asked(gw, req, app) is None
    seconds = request_deadline_s(
        request_slo_ms=req.controls.latency_slo_ms,
        app_slo_ms=app.latency_slo_ms,
        pinned=pinned,
        reasoning=req.params.reasoning is not None,
        attempt_s=gw.config.reliability.timeouts.api.attempt_s,
    )
    ctx = RunCtx(
        gw=gw,
        req=req,
        app=app,
        deadline=Deadline.after(gw.clock, seconds),
        rng=request_rng(req.request_id, gw.config.seed),
        prompt_tokens=_HEURISTIC.count_request(req),
    )
    run = _Run(
        ctx=ctx,
        principal=principal,
        started=gw.clock.monotonic(),
        limit_key=(principal.key_id, req.app),
    )
    ctx.span = spans.start_request(gw, req)
    gw.inflight += 1
    return run


def _guard(run: _Run) -> None:
    """Pass the guards in order, cheapest first, holding the slots that `_end` gives back."""
    ctx = run.ctx
    gw, req, app = ctx.gw, ctx.req, ctx.app
    gw.admission.enter(app.priority)
    run.admitted = True
    limits = gw.config.reliability.limits
    check_size(
        req,
        max_messages=limits.max_messages,
        max_tools=limits.max_tools,
        max_message_mb=limits.max_message_mb,
    )
    client = ClientLimits(rpm=app.limits.rpm, tpm=app.limits.tpm, concurrent=app.limits.concurrent)
    wait = gw.client_limits.check(run.limit_key, client, ctx.prompt_tokens)
    if wait is not None:
        raise ClientRateLimited(f"rate limit for app {req.app} reached", retry_after_s=wait)
    run.limited = True
    _govern(run)
    # A sample of `n` repeats its request on purpose, which is no loop.
    if app.loop_guard and req.sample_of is None:
        key, explicit = session_key(req)
        if req.controls.approval_id and _loop_approved(run, key):
            gw.loop_guard.reset(key)
        try:
            gw.loop_guard.check(
                key, fingerprint(req), explicit=explicit, request_turns=request_turns(req)
            )
        except LoopDetected as exc:
            gw.metrics.loop_detected_total.labels(req.app).inc()
            # Going on needs a human, whose approval resets this session's count (design section 12.8).
            subject = Subject("request", req.app, run.principal.key_id)
            approval = gw.governance.approvals.create(
                "loop_detected", subject, summary={"session": key, "reason": exc.message}
            )
            _notify(gw, approval)
            raise LoopDetected(exc.message, approval_id=approval.id) from exc


def _govern(run: _Run) -> None:
    """Find the request's lease and budgets, and refuse it when a budget set to block is spent."""
    ctx = run.ctx
    gw, req = ctx.gw, ctx.req
    gov = gw.governance
    lease_id = gov.lease_for(
        req.controls.lease_id, req.controls.session_id, app=req.app, key_id=run.principal.key_id
    )
    ctx.scope = gov.scope(
        req.app, ctx.app.budgets, run.principal.key_id, run.principal.budget_ids, lease_id
    )
    for budget in gov.book.exhausted(ctx.scope, synthetic=True):
        if budget.on_hard == "block":
            raise BudgetExhausted(f"budget {budget.id} is spent for this period", budget=budget.id)
        if budget.period == "lease" and budget.on_hard == "error":
            raise LeaseExhausted(f"lease {lease_id} is spent")


def _loop_approved(run: _Run, session: str) -> bool:
    """Whether the request names an approved `loop_detected` approval for its own session, which it uses up."""
    gov = run.ctx.gw.governance
    approval = gov.approvals.get(run.ctx.req.controls.approval_id or "")
    if (
        approval is None
        or approval.rule != "loop_detected"
        or approval.state != "approved"
        or approval.key_id != run.principal.key_id
        or approval.summary.get("session") != session
    ):
        return False
    gov.approvals.consume(approval.id, run.ctx.req.request_id)
    run.approval_checked = True
    return True


def _notify(gw: Gateway, approval: Approval, preview: str | None = None) -> None:
    task = asyncio.get_running_loop().create_task(
        gw.governance.notify(approval, gw.scraper.client, preview), name="approval-notify"
    )
    gw.background.add(task)
    task.add_done_callback(gw.background.discard)


async def _route(
    run: _Run, exclude: frozenset[str] = frozenset(), *, unfinished: bool = False
) -> Routed:
    ctx = run.ctx
    gw = ctx.gw
    lease_models: tuple[str, ...] = ("*",)
    if ctx.scope is not None and ctx.scope.lease_id is not None:
        lease = gw.governance.leases.get(ctx.scope.lease_id)
        if lease is not None:
            lease_models = tuple(lease.allowed_models)
    with gw.tracing.route_span(ctx.span) as span:
        routed = await route(
            gw,
            ctx.req,
            run.principal,
            ctx.app,
            scope=ctx.scope,
            exclude=exclude,
            lease_models=lease_models,
            unfinished=unfinished,
            spent_usd=sum(a.cost_nusd or 0 for a in ctx.attempts) / 1e9,
        )
        spans.note_route(span, routed)
    decision = routed.decision
    if decision is not None:
        policy = routed.policy_name
        gw.metrics.decisions_total.labels(policy, decision.model, decision.features.task).inc()
        if decision.degraded:
            gw.metrics.degraded_total.labels(decision.degraded).inc()
        if decision.explored:
            gw.metrics.explorations_total.labels(policy).inc()
    if routed.decision is None and lease_models != ("*",):
        model = routed.targets[0].model if routed.targets else ctx.req.requested_model
        if not any(fnmatch.fnmatchcase(model, g) for g in lease_models):
            raise ModelNotAllowed(f"the lease does not allow {model}")
    return routed


def _approval_fingerprint(req: CanonicalRequest) -> str:
    """What an approval covers, which is the conversation's end and tools, the model, the output
    limit and the policy, so an approved request cannot be swapped for a dearer one."""
    parts = [
        fingerprint(req),
        req.requested_model,
        req.params.max_output_tokens,
        req.controls.policy,
    ]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:32]


def _subject(run: _Run, routed: Routed) -> tuple[Subject, int]:
    """What an approval rule reads of a routed request, and the estimated cost of its first model."""
    ctx, target = run.ctx, routed.targets[0]
    cost = estimate_nusd(ctx.gw, target.request or ctx.req, target) or 0
    app, key, task = ctx.req.app, run.principal.key_id, ctx.req.controls.task
    return Subject("request", app, key, target.model, task, cost / 1e9), cost


async def _approve(run: _Run) -> None:
    """Let a request through, route around a rule, hold it for a human or refuse it (design section 11.3)."""
    ctx = run.ctx
    gw, req = ctx.gw, ctx.req
    gov = gw.governance
    routed = run.routed
    if routed is None or not routed.targets or ctx.scope is None or run.approval_checked:
        return
    subject, cost = _subject(run, routed)
    if req.controls.approval_id:
        approval = gov.resend(
            req.controls.approval_id,
            key_id=run.principal.key_id,
            app=req.app,
            fingerprint=_approval_fingerprint(req),
        )
        run.approval_id = approval.id if approval.scope == "request" else None
        return
    rule = gov.check(subject, ctx.scope)
    if rule is None or gov.approvals.standing_for(subject, cost) is not None:
        return
    mode = ctx.app.approval_mode or gw.config.approvals.default_mode
    wait = req.controls.approval_wait_s or 0
    if mode == "fail_fast" and wait > 0:
        mode = "hold"
    if mode == "degrade" and routed.decision is not None:
        avoid = frozenset(
            str(c["model"])
            for c in routed.trace.get("candidates", [])
            if gov.check(
                replace(
                    subject,
                    model=str(c["model"]),
                    estimated_cost_usd=float(c.get("cost_usd") or 0.0),
                ),
                ctx.scope,
            )
            is not None
        )
        try:
            alternative = await _route(run, exclude=avoid)
        except GatewayError:
            alternative = None
        if alternative is not None and alternative.targets:
            alternative.headers["x-switchyard-degraded"] = "approval_avoided"
            run.routed = alternative
            return
    approval = gov.approvals.create(rule.name, subject, fingerprint=_approval_fingerprint(req))
    _notify(gw, approval)
    if mode == "hold":
        limit = gw.config.approvals.hold_max_s
        decided = await gov.approvals.wait(approval.id, min(limit, wait) if wait else limit)
        if decided is not None and decided.state == "approved":
            run.approval_id = approval.id
            return
    raise ApprovalRequired(
        f"rule {rule.name} needs an approval for this request",
        approval_id=approval.id,
        rule=rule.name,
    )


def _end(run: _Run) -> None:
    if run.finished:
        return
    run.finished = True
    gw = run.ctx.gw
    spans.finish_attempts(run.ctx)
    if run.ctx.span is not None:
        run.ctx.span.end()
    if run.limited:
        gw.client_limits.release(run.limit_key)
    if run.admitted:
        gw.admission.exit()
    gw.inflight -= 1


def _record(
    run: _Run,
    *,
    target: Target | None,
    response: CanonicalResponse | None,
    status: str,
    http_status: int,
    error_code: str | None = None,
    cache_result: str = "miss",
    served_model: str | None = None,
) -> None:
    ctx = run.ctx
    gw, req = ctx.gw, ctx.req
    total_ms = (gw.clock.monotonic() - run.started) * 1000.0
    usage = response.usage if response else None
    estimate, cost, savings = request_totals(ctx.attempts)
    run.cost_nusd = cost
    if status == "ok":
        _account(run, target, cost, savings)
    routed = run.routed
    trace = routed.trace if routed is not None else run.failed_trace
    decision = routed.decision if routed is not None else None
    if status == "ok" and target is not None:
        for kind in context_transforms(routed, target, response):
            gw.metrics.context_transforms_total.labels(kind).inc()
    spans.note_request(
        ctx.span,
        status=status,
        error_code=error_code,
        cost_nusd=cost,
        cache=cache_result,
        model=target.model if target else served_model,
    )
    gw.ledger.submit(
        "requests",
        request_row(
            req,
            sensitivity=req.controls.sensitivity or ctx.app.sensitivity,
            catalog_version=gw.catalog.version,
            config_hash=gw.config_hash,
            final_model=target.model if target else served_model,
            cache_result=cache_result,
            status=status,
            http_status=http_status,
            error_code=error_code,
            usage=usage,
            ttft_ms=response.timings.ttft_ms if response else None,
            total_ms=total_ms,
            overhead_us=max(0.0, total_ms - ctx.upstream_ms) * 1000.0,
            est_cost_nusd=estimate,
            cost_nusd=cost,
            cache_savings_nusd=savings,
            extra=_routing_columns(req, routed, trace),
        ),
    )
    if (
        status == "ok"
        and target is not None
        and response is not None
        and routed is not None
        and routed.view is not None
    ):
        record_sent(
            gw, routed.view, target, target.request or req, response.usage.cached_input_tokens
        )
        if ctx.app.escalation.enabled and any(a.status == "error" for a in ctx.attempts):
            # The gateway had to retry or fall back, which is a trouble signal (section 7.11).
            routed.view.session.retries += 1
    if trace is not None:
        plan = trace.get("plan") or {}
        exploration = trace.get("exploration") or {}
        gw.ledger.submit(
            "decisions",
            {
                "request_id": req.request_id,
                "trace_json": json.dumps(trace, sort_keys=True),
                "chosen_model": plan.get("model"),
                "plan_type": plan.get("type"),
                # The exact propensity, which the trace shows rounded (design section 7.9).
                "propensity": decision.propensity
                if decision is not None
                else float(exploration.get("propensity", 1.0)),
                "explored": int(decision.explored) if decision else 0,
                "snapshot_hash": routed.snapshot_hash if routed is not None else "",
                "escalation": escalation_text(trace),
            },
        )
    for attempt in ctx.attempts:
        gw.ledger.submit("attempts", attempt_row(req.request_id, attempt))
    for outcome in run.cascade.outcomes if run.cascade is not None else []:
        for signal in outcome.signals:
            gw.ledger.submit(
                "verifier_results",
                {
                    "request_id": req.request_id,
                    "step": outcome.step,
                    "verifier": signal.verifier,
                    "score": signal.score,
                    "passed": None if signal.passed is None else int(signal.passed),
                    "details_json": json.dumps(signal.details, sort_keys=True),
                },
            )
    if run.finish is not None:
        said = run.finish.as_dict()
        gw.ledger.submit(
            "verifier_results",
            {
                "request_id": req.request_id,
                "step": 0,
                "verifier": VERIFIER,
                "score": float(run.finish.done is not False),
                "passed": None if run.finish.done is None else int(run.finish.done),
                "details_json": json.dumps(said, sort_keys=True),
            },
        )
    if routed is not None and routed.embedding is not None and status != "dry_run":
        vector = np.asarray(routed.embedding, dtype=np.float16)
        gw.ledger.submit(
            "request_embeddings",
            {
                "request_id": req.request_id,
                "model": gw.config.router.embedder.model,
                "dim": int(vector.size),
                "vector": vector.tobytes(),
                "created_at": utc_iso(req.received_at),
            },
        )
    if status == "ok" and response is not None and target is not None:
        maybe_audit(gw, req, ctx.app, response)
    if status != "dry_run" and req.sample_of is None:
        earlier = gw.repeats.observe(
            session_key(req)[0],
            fingerprint(req),
            req.request_id,
            gw.clock.monotonic(),
            answered=status == "ok",
        )
        if earlier is not None:
            infer_reject(gw, earlier)
    # Capture keeps the full content for `switchyard dataset build` (design section 14.1).
    store = "full" if ctx.app.capture else ctx.app.store_content
    if app_payload_days(ctx.app, gw.config.storage.retention_days.payloads) == 0:
        store = "none"  # zero days means the content is never stored (design section 13.7)
    payload = payload_row(req, response, store_content=store)
    if payload is not None:
        gw.ledger.submit("payloads", payload)
    model_label = target.model if target else "none"
    location = "local" if target and target.local else "api"
    gw.metrics.requests_total.labels(req.app, req.inbound, model_label, location, status).inc()
    gw.metrics.request_duration.labels(req.app, model_label, str(req.stream).lower()).observe(
        total_ms / 1000.0
    )
    if target is not None and response is not None and not response.usage.estimated:
        ratio = gw.tokens.observe(target.model, req, response.usage.input_tokens)
        gw.metrics.token_estimate_error_ratio.labels(target.model).observe(ratio)
    if cost and target is not None:
        gw.metrics.cost_usd_total.labels(req.app, target.model, "cash").inc(cost / 1e9)
    if savings and target is not None:
        gw.metrics.cache_savings_usd_total.labels(req.app, target.model).inc(max(savings, 0) / 1e9)
    gw.remember(
        {
            "id": req.request_id,
            "object": "switchyard.request",
            "key_id": req.key_id,
            "app": req.app,
            "inbound": req.inbound,
            "requested_model": req.requested_model,
            "final_model": target.model if target else None,
            "status": status,
            "http_status": http_status,
            "error_code": error_code,
            "stream": req.stream,
            "usage": usage.model_dump() if usage else None,
            "cost_usd": usd_or_none(cost),
            "cost_breakdown": {
                "estimated_usd": usd_or_none(estimate),
                "cache_savings_usd": usd_or_none(savings),
            },
            "timings": {
                "ttft_ms": response.timings.ttft_ms if response else None,
                "total_ms": total_ms,
                "overhead_ms": max(0.0, total_ms - ctx.upstream_ms),
            },
            "attempts": [attempt_summary(a) for a in ctx.attempts],
            "decision": trace,
            "cache": run.cache_info,
            "cascade": [o.as_dict() for o in run.cascade.outcomes] if run.cascade else None,
            "finish_check": run.finish.as_dict() if run.finish else None,
        }
    )
    if response is not None:
        if response.timings.ttft_ms is not None:
            gw.metrics.ttft.labels(req.app, model_label).observe(response.timings.ttft_ms / 1000.0)
        u = response.usage
        for kind, value in (
            ("input", u.input_tokens),
            ("cached_input", u.cached_input_tokens),
            ("cache_write", u.cache_write_tokens),
            ("output", u.output_tokens),
            ("reasoning", u.reasoning_tokens),
        ):
            if value:
                gw.metrics.tokens_total.labels(model_label, kind).inc(value)
    gw.log.info(
        "request.completed",
        request_id=req.request_id,
        app=req.app,
        model=model_label,
        status=status,
        http_status=http_status,
        attempts=len(ctx.attempts),
        total_ms=round(total_ms, 1),
    )


def _stage(gw: Gateway, name: str, since: float) -> float:
    """Observe one stage of a request's own overhead (design section 12.9) and return the time now."""
    now = time.perf_counter()
    gw.metrics.overhead.labels(stage=name).observe(now - since)
    return now


def moved(routed: Routed | None) -> bool:
    """Whether this request moved its session to the strong model, which a lease counts once."""
    found = (routed.trace.get("escalation") or {}) if routed is not None else {}
    return bool(found.get("applied")) and not found.get("held")


def escalation_text(trace: dict[str, Any] | None) -> str | None:
    """The ledger's short account of a session's escalation, such as 'tool_errors 2/2' when the
    session moved on this request, 'held' while it keeps the strong model, or why it could not."""
    found = (trace or {}).get("escalation")
    if not found:
        return None
    if not found.get("applied"):
        return f"blocked: {found.get('blocked')}"
    return "held" if found.get("held") else "; ".join(found.get("reasons") or [])


def _account(run: _Run, target: Target | None, cost: int | None, savings: int | None) -> None:
    """Use up a one-off approval and count the call against its lease, once the request has succeeded."""
    gov = run.ctx.gw.governance
    if run.approval_id is not None:
        gov.approvals.consume(run.approval_id, run.ctx.req.request_id)
        run.approval_id = None
    scope = run.ctx.scope
    if scope is not None and scope.lease_id is not None and target is not None:
        gov.leases.record(
            scope.lease_id,
            model=target.model,
            cost_nusd=cost or 0,
            local=target.local,
            cache_savings_nusd=savings or 0,
            escalated=(run.cascade is not None and len(run.cascade.outcomes) > 1)
            or moved(run.routed),
        )


async def complete(gw: Gateway, req: CanonicalRequest, principal: Principal) -> Result:
    run = _new_run(gw, req, principal)
    target: Target | None = None
    try:
        t = time.perf_counter()
        _guard(run)
        t = _stage(gw, "guard", t)
        cached = await _from_cache(run)
        t = _stage(gw, "cache", t)
        if cached is not None:
            return cached
        run.routed = await _route(run)
        await _approve(run)
        _stage(gw, "route", t)
        return await _serve(run)
    except UpstreamError as exc:
        mapped = _gateway_error(exc)
        _record(
            run,
            target=target,
            response=None,
            status="error",
            http_status=mapped.status,
            error_code=mapped.code,
        )
        raise mapped from exc
    except GatewayError as exc:
        run.failed_trace = exc.details.get("trace")
        _record(
            run,
            target=None,
            response=None,
            status="error",
            http_status=exc.status,
            error_code=exc.code,
        )
        raise
    finally:
        _end(run)


async def stream(gw: Gateway, req: CanonicalRequest, principal: Principal) -> StreamHandle:
    run = _new_run(gw, req, principal)

    async def discard(opened: OpenStream) -> None:
        # A hedged stream that lost the race still holds a backend slot.
        await close_stream(opened.upstream)
        gw.admission.backend_exit(opened.target.provider_id)
        if opened.hold is not None:
            await opened.hold.aclose()
        # It streamed for a moment, and what that cost is unknown, so it keeps its whole reservation.
        if opened.reservation is not None:
            await gw.governance.settle(opened.reservation, opened.reservation.amount_nusd)

    try:
        _guard(run)
        run.routed = await _route(run)
        await _approve(run)
        buffered = run.routed.steps and run.ctx.app.cascade_streaming == "buffer"
        if buffered or check_for(run.ctx.app, run.ctx.req, run.routed) is not None:
            # A buffered cascade runs as an ordinary answer and replays it as a stream, and so
            # does an answer that the finish check may stop, which it has to see as a whole.
            served = await _serve(run)
            _end(run)
            return _replay(served, run)
        opened, target = await run_plan(run.ctx, run.routed.targets, attempt_open_stream, discard)
    except UpstreamError as exc:
        mapped = _gateway_error(exc)
        _record(
            run,
            target=None,
            response=None,
            status="error",
            http_status=mapped.status,
            error_code=mapped.code,
        )
        _end(run)
        raise mapped from exc
    except GatewayError as exc:
        run.failed_trace = exc.details.get("trace")
        _record(
            run,
            target=None,
            response=None,
            status="error",
            http_status=exc.status,
            error_code=exc.code,
        )
        _end(run)
        raise
    return _handle(run, opened, target)


def _handle(run: _Run, opened: OpenStream, target: Target) -> StreamHandle:
    ctx = run.ctx
    gw = ctx.gw
    acc = StreamAccumulator(model=target.model, backend_id=target.provider_id)
    for event in opened.buffered:
        acc.add(event, gw.clock.monotonic())
    idle_s = timeouts_for(gw, target).idle_s
    attempt = opened.attempt

    async def events() -> AsyncIterator[StreamEvent]:
        status, error_code, finished = "ok", None, False
        try:
            for event in opened.buffered:
                yield event
            while True:
                try:
                    event = await next_within(
                        opened.upstream, idle_s, phase="idle", backend_id=target.provider_id
                    )
                except StopAsyncIteration:
                    break
                acc.add(event, gw.clock.monotonic())
                yield event
            finished = True
        except UpstreamError as exc:
            # Mark the outcome before yielding, because the writer stops
            # reading after an error event and closes this generator there.
            status, error_code, finished = "error", "stream_interrupted", True
            attempt.status, attempt.error_class = "error", type(exc).__name__
            if type(exc).counts_against_breaker:
                gw.breaker(target.provider_id, target.model).record_failure()
            yield StreamError(code="stream_interrupted", message=exc.message)
        finally:
            if not finished:
                status = "cancelled"
            await close_stream(opened.upstream)
            gw.admission.backend_exit(target.provider_id)
            if opened.hold is not None:
                await opened.hold.aclose()
            ended = gw.clock.monotonic()
            attempt.total_ms = (ended - opened.started) * 1000.0
            ctx.upstream_ms += attempt.total_ms
            response = acc.response(
                prompt_estimate=ctx.prompt_tokens,
                started_at=opened.started,
                ended_at=ended,
                finish="cancelled" if status == "cancelled" else None,
            )
            attempt.usage, attempt.ttft_ms = response.usage, response.timings.ttft_ms
            attempt.provider_request_id = response.provider_request_id
            attempt.transforms = list(response.transforms)
            spans.note_response(ctx, attempt, response)
            settle_attempt(gw, target, attempt, response.usage, opened.backend_load)
            await gw.governance.settle(opened.reservation, attempt.cost_nusd)
            _record(
                run,
                target=target,
                response=response,
                status=status,
                http_status=200,
                error_code=error_code,
            )
            _end(run)

    return StreamHandle(
        headers=_headers(ctx.req, target, run.routed),
        model=target.model,
        events=events(),
        response_id=getattr(opened.buffered[0], "id", "") if opened.buffered else "",
        origin_provider=reasoning_origin(target),
    )


def _routing_columns(
    req: CanonicalRequest, routed: Routed | None, trace: dict[str, Any] | None
) -> dict[str, Any]:
    """The request row's routing columns, which come from the trace when there is one."""
    features = (trace or {}).get("features") or {}
    policy = (trace or {}).get("policy") or {}
    return {
        "task": features.get("task", req.controls.task),
        "prompt_family": features.get("prompt_family"),
        "policy_name": policy.get("name"),
        "policy_version": policy.get("version"),
        "router_version": routed.router_version if routed is not None else None,
    }


def context_transforms(
    routed: Routed | None, target: Target | None, response: CanonicalResponse | None = None
) -> list[str]:
    """What changed the request that served, which is the decision's own transforms for the
    chosen model, such as 'reasoning_disabled', then the fitting steps of the target, and then
    what the adapter's translation lost on the way to the model, such as 'schema_closed'."""
    decision = routed.decision if routed is not None else None
    out: list[str] = []
    if decision is not None and (target is None or target.model == decision.model):
        out += decision.transforms
    if target is not None:
        out += target.transforms
    if response is not None:
        out += [t for t in response.transforms if t not in out]
    return out


def _trace_object(
    gw: Gateway,
    req: CanonicalRequest,
    routed: Routed | None,
    target: Target | None = None,
    response: CanonicalResponse | None = None,
) -> dict[str, Any]:
    """The `switchyard` object of a non-streaming response with `include_trace` (design section 5.4)."""
    summary = gw.recent.get(req.request_id, {})
    return {
        "request_id": req.request_id,
        "decision": routed.trace if routed is not None else None,
        "cost_usd": summary.get("cost_usd"),
        "cost_breakdown": summary.get("cost_breakdown"),
        "attempts": summary.get("attempts", []),
        "cascade": summary.get("cascade"),
        "finish_check": summary.get("finish_check"),
        "context_transforms": context_transforms(routed, target, response),
    }


async def dry_run(
    gw: Gateway, req: CanonicalRequest, principal: Principal
) -> tuple[dict[str, Any], dict[str, str]]:
    """Decide without calling a model, and answer with the decision (design sections 5.3 and 5.4)."""
    run = _new_run(gw, req, principal)
    req = run.ctx.req
    try:
        run.routed = await route(gw, req, principal, run.ctx.app)
        _record(run, target=None, response=None, status="dry_run", http_status=200)
        body = {
            "object": "switchyard.decision",
            "switchyard": {
                "request_id": req.request_id,
                "decision": run.routed.trace,
                "targets": [
                    {"model": t.model, "provider": t.provider_id} for t in run.routed.targets
                ],
            },
        }
        return body, _headers(req, None, run.routed)
    except GatewayError as exc:
        run.failed_trace = exc.details.get("trace")
        _record(
            run,
            target=None,
            response=None,
            status="error",
            http_status=exc.status,
            error_code=exc.code,
        )
        raise
    finally:
        _end(run)


def _cascade_budget(run: _Run) -> int:
    controls, app = run.ctx.req.controls, run.ctx.app
    cap = controls.max_cost_usd if controls.max_cost_usd is not None else app.max_cost_usd
    return round(cap * 1e9)


async def _finish(
    run: _Run, check: FinishCheckConfig, response: CanonicalResponse, target: Target
) -> tuple[CanonicalResponse, Target]:
    """The answer to give when a cheap model wants to end a session, which is its own when the
    work is done and the strong model's next step when it is not (design section 7.11).

    The session is held on the strong model only once that model has answered,
    so when it cannot take the request, needs an approval or fails, the first
    answer goes out and the session goes on as before.
    """
    ctx, gw, req = run.ctx, run.ctx.gw, run.ctx.req
    level = request_sensitivity(gw, req, ctx.app)
    readers = permitted(targets_for(gw, check.model), level, ctx.app.allowed_providers)
    run.finish = await check_finish(ctx, check, readers, response)
    if run.finish.done is not False:
        return response, target
    first = len(ctx.attempts)
    try:
        again = await _route(run, unfinished=True)
        decision = again.decision
        found = again.trace.get("escalation") or {}
        if decision is None or not found.get("applied") or decision.model == target.model:
            raise NoFeasibleModel(f"no stronger model could take it ({found.get('blocked')})")
        subject, cost = _subject(run, again)
        rule = gw.governance.check(subject, ctx.scope) if ctx.scope is not None else None
        if rule is not None and gw.governance.approvals.standing_for(subject, cost) is None:
            raise ApprovalRequired(f"rule {rule.name} needs an approval for {decision.model}")
        answer = await run_plan(ctx, again.targets, attempt_complete)
    except (GatewayError, UpstreamError) as exc:
        gw.log.warning("finish_check.not_moved", request_id=req.request_id, why=exc.message)
        run.finish = replace(run.finish, why=f"the session could not move: {exc.message}")
        return response, target
    finally:
        for attempt in ctx.attempts[first:]:
            attempt.step = STRONG_STEP
    run.routed = again
    if again.view is not None:
        hold_escalation(gw, again.view.session, decision)
    return answer


async def _serve(run: _Run) -> Result:
    """Answer a routed request, through its cascade when the plan has one, and record it."""
    ctx, gw, req = run.ctx, run.ctx.gw, run.ctx.req
    assert run.routed is not None
    if run.routed.steps:
        features = run.routed.trace.get("features") or {}
        run.cascade = await run_cascade(
            ctx,
            run.routed.steps,
            task=str(features.get("task") or "other"),
            budget_nusd=_cascade_budget(run),
            calibration=gw.verifier_calibration,
        )
        response, target = run.cascade.response, run.cascade.target
    else:
        response, target = await run_plan(ctx, run.routed.targets, attempt_complete)
        check = check_for(ctx.app, req, run.routed)
        ends = not response.message.tool_calls and target.model != ctx.app.escalation.model
        if check is not None and ends:
            response, target = await _finish(run, check, response, target)
    total = sum(a.total_ms or 0.0 for a in ctx.attempts)
    response = _stamp_reasoning(
        response.model_copy(
            update={"timings": response.timings.model_copy(update={"total_ms": total})}
        ),
        target,
    )
    t = time.perf_counter()
    _record(run, target=target, response=response, status="ok", http_status=200)
    _store(run, response)
    _stage(gw, "record", t)
    if run.routed.view is not None and transforms_allowed(req, ctx.app):
        windows = [w for t in run.routed.targets if (w := t.entry.capabilities.context_window)]
        level = request_sensitivity(gw, req, ctx.app)
        maybe_compact(gw, req, run.routed.view, windows, level, ctx.app.allowed_providers)
    headers = _headers(req, target, run.routed)
    if run.cost_nusd is not None:
        headers["x-switchyard-cost-usd"] = format_usd(run.cost_nusd)
    if run.cascade is not None:
        # The pre-call decision's degradation, such as an unmet floor, does not
        # describe a cascade, whose answers its verifiers judged.
        headers.pop("x-switchyard-degraded", None)
        headers["x-switchyard-cascade-steps"] = str(len(run.cascade.outcomes))
        if run.cascade.degraded:
            headers["x-switchyard-degraded"] = run.cascade.degraded
    extra = (
        _trace_object(gw, req, run.routed, target, response) if req.controls.include_trace else None
    )
    return Result(response=response, headers=headers, switchyard=extra, target=target)


STREAM_ONLY_HEADERS = ("x-switchyard-cost-usd", "x-switchyard-cascade-steps")


def _replay(served: Result, run: _Run) -> StreamHandle:
    """A finished answer replayed as stream events, which is how `cascade_streaming: buffer` streams."""
    resp = served.response

    async def events() -> AsyncIterator[StreamEvent]:
        yield StreamStart(
            id=resp.id, model=resp.model, provider_request_id=resp.provider_request_id
        )
        for part in resp.message.parts:
            if isinstance(part, ReasoningPart):
                signature = part.opaque.get("signature") if part.opaque else None
                yield ReasoningDelta(text=part.text or "", signature=signature)
        text = resp.message.text()
        for start in range(0, len(text), 64):
            yield TextDelta(text=text[start : start + 64])
        for i, call in enumerate(resp.message.tool_calls):
            yield ToolCallDelta(index=i, id=call.id, name=call.name, arguments=call.arguments)
        yield Finish(finish_reason=resp.finish_reason, stop_sequence=resp.stop_sequence)
        yield UsageEvent(usage=resp.usage)

    headers = {k: v for k, v in served.headers.items() if k not in STREAM_ONLY_HEADERS}
    target = served.target
    return StreamHandle(
        headers=headers,
        model=resp.model,
        events=events(),
        response_id=resp.id,
        origin_provider=reasoning_origin(target) if target is not None else "anthropic",
    )


def _policy_label(gw: Gateway, app: AppConfig) -> str:
    """The app's policy with its version, so changing a policy's config retires its cached answers."""
    policy = all_policies(gw.config.policies).get(app.policy)
    return f"{app.policy}@{policy_version(policy)}" if policy is not None else app.policy


def _cache_modes(req: CanonicalRequest, app: AppConfig) -> tuple[bool, bool]:
    """Whether the exact and the semantic cache may serve, where a request can narrow but never widen
    its app's caching, and an app that stores no content caches nothing (design sections 5.3 and 9.6)."""
    mode = req.controls.cache or "default"
    if mode == "off" or app.store_content == "none" or req.stream:
        return False, False
    exact = app.cache.exact and mode in ("default", "exact", "semantic")
    semantic = app.cache.semantic and mode in ("default", "semantic")
    return exact, semantic


async def _from_cache(run: _Run) -> Result | None:
    ctx, gw, req = run.ctx, run.ctx.gw, run.ctx.req
    exact_on, semantic_on = _cache_modes(req, ctx.app)
    now = gw.clock.monotonic()
    counted = gw.metrics.response_cache_total
    if exact_on and repeatable(req):
        found = gw.exact_cache.get(exact_key(req, _policy_label(gw, ctx.app)), now)
        counted.labels("exact", "miss" if found is None else "hit").inc()
        if found is not None:
            run.cache_info = {"kind": "exact"}
            return _cached_result(run, found, "exact")
    if semantic_on:
        scope = semantic_scope(req, prompt_family(req, req.controls.tags))
        if scope is not None:
            text = req.messages[-1].text()
            vector = await gw.embeddings.embed(text)
            hit = gw.semantic_cache.lookup(scope, text, vector, now)
            counted.labels("semantic", "miss" if hit is None else "hit").inc()
            if hit is not None:
                run.cache_info = {
                    "kind": "semantic",
                    "matched_request": hit.entry.request_id,
                    "similarity": round(hit.similarity, 6),
                }
                return _cached_result(run, hit.entry.response, "semantic")
            run.semantic = (scope, text, vector)
    return None


def _cached_result(run: _Run, response: CanonicalResponse, kind: str) -> Result:
    req = run.ctx.req
    _record(
        run,
        target=None,
        response=None,
        status="ok",
        http_status=200,
        cache_result=kind,
        served_model=response.model,
    )
    headers = {
        "x-switchyard-request-id": req.request_id,
        "x-switchyard-cache": kind,
        "x-switchyard-model": response.model,
        "x-switchyard-cost-usd": format_usd(0),
    }
    extra = _trace_object(run.ctx.gw, req, None) if req.controls.include_trace else None
    return Result(response=response, headers=headers, switchyard=extra)


def _store(run: _Run, response: CanonicalResponse) -> None:
    """Keep an answer for the caches that may serve it again."""
    ctx, gw, req = run.ctx, run.ctx.gw, run.ctx.req
    exact_on, semantic_on = _cache_modes(req, ctx.app)
    now = gw.clock.monotonic()
    # An answer is content, so only an app that stores full content keeps it on disk.
    kept = req.app if ctx.app.store_content == "full" else None
    if exact_on and repeatable(req):
        key = exact_key(req, _policy_label(gw, ctx.app))
        gw.exact_cache.put(key, response, now, app=kept)
    if semantic_on and run.semantic is not None:
        scope, text, vector = run.semantic
        entry = SemanticEntry(req.request_id, text, vector, response, now)
        gw.semantic_cache.put(scope, entry, app=kept)
