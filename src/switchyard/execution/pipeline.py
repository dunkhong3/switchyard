"""The request pipeline, from a canonical request to an answer, a ledger row and metrics.

Every request first passes the guards, which are admission control, size
limits, the client's rate limits and the loop guard (design sections 12.4,
12.5 and 12.8). Its plan then runs through `execution.attempts` under one
deadline. Every request leaves exactly one ledger row, whatever happened to
it, and errors leave as the typed gateway errors the API layer turns into
HTTP responses.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from switchyard.cache.responses import SemanticEntry, exact_key, repeatable, semantic_scope
from switchyard.context.tokenizers import HeuristicCounter
from switchyard.core.clock import Deadline
from switchyard.core.config import AppConfig
from switchyard.core.errors import (
    ClientRateLimited,
    GatewayError,
    LoopDetected,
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
from switchyard.execution.caching import record_sent
from switchyard.execution.cascade import CascadeResult, run_cascade
from switchyard.execution.compactor import maybe_compact
from switchyard.execution.costing import (
    attempt_summary,
    request_totals,
    settle_attempt,
    usd_or_none,
)
from switchyard.execution.gateway import Gateway, Principal
from switchyard.execution.plan import (
    Target,
    fingerprint,
    request_turns,
    session_key,
)
from switchyard.execution.records import attempt_row, payload_row, request_row
from switchyard.execution.routing import Routed, asked, transforms_allowed
from switchyard.execution.routing import decide as route
from switchyard.reliability.admission import check_size
from switchyard.reliability.ratelimit import ClientLimits
from switchyard.reliability.timeouts import next_within, request_deadline_s
from switchyard.routing.engine import policy_version
from switchyard.routing.features import prompt_family
from switchyard.routing.virtual import all_policies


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
    cache_info: dict[str, Any] | None = None
    semantic: tuple[str, str, Any] | None = None
    failed_trace: dict[str, Any] | None = field(default=None)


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
    return UpstreamFailed(exc.message)


def _new_run(gw: Gateway, req: CanonicalRequest, principal: Principal) -> _Run:
    app = gw.app_settings(req.app)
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
    if app.loop_guard:
        key, explicit = session_key(req)
        try:
            gw.loop_guard.check(
                key, fingerprint(req), explicit=explicit, request_turns=request_turns(req)
            )
        except LoopDetected:
            gw.metrics.loop_detected_total.labels(req.app).inc()
            raise


def _end(run: _Run) -> None:
    if run.finished:
        return
    run.finished = True
    gw = run.ctx.gw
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
    routed = run.routed
    trace = routed.trace if routed is not None else run.failed_trace
    decision = routed.decision if routed is not None else None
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
                "propensity": float(exploration.get("propensity", 1.0)),
                "explored": int(decision.explored) if decision else 0,
                "snapshot_hash": routed.snapshot_hash if routed is not None else "",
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
    payload = payload_row(req, response, store_content=ctx.app.store_content)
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
        run.routed = await route(gw, req, principal, run.ctx.app)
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

    try:
        _guard(run)
        run.routed = await route(gw, req, principal, run.ctx.app)
        if run.routed.steps and run.ctx.app.cascade_streaming == "buffer":
            # A buffered cascade runs as an ordinary answer and replays it as a stream.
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
            settle_attempt(gw, target, attempt, response.usage, opened.backend_load)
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


def _trace_object(gw: Gateway, req: CanonicalRequest, routed: Routed | None) -> dict[str, Any]:
    """The `switchyard` object of a non-streaming response with `include_trace` (design section 5.4)."""
    summary = gw.recent.get(req.request_id, {})
    decision = routed.decision if routed is not None else None
    return {
        "request_id": req.request_id,
        "decision": routed.trace if routed is not None else None,
        "cost_usd": summary.get("cost_usd"),
        "cost_breakdown": summary.get("cost_breakdown"),
        "attempts": summary.get("attempts", []),
        "cascade": summary.get("cascade"),
        "context_transforms": list(decision.transforms) if decision is not None else [],
    }


async def dry_run(
    gw: Gateway, req: CanonicalRequest, principal: Principal
) -> tuple[dict[str, Any], dict[str, str]]:
    """Decide without calling a model, and answer with the decision (design sections 5.3 and 5.4)."""
    run = _new_run(gw, req, principal)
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
        maybe_compact(gw, req, run.routed.view, windows)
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
    extra = _trace_object(gw, req, run.routed) if req.controls.include_trace else None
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
    if exact_on and repeatable(req):
        found = gw.exact_cache.get(exact_key(req, _policy_label(gw, ctx.app)), now)
        if found is not None:
            run.cache_info = {"kind": "exact"}
            return _cached_result(run, found, "exact")
    if semantic_on:
        scope = semantic_scope(req, prompt_family(req, req.controls.tags))
        if scope is not None:
            text = req.messages[-1].text()
            vector = await gw.embeddings.embed(text)
            hit = gw.semantic_cache.lookup(scope, text, vector, now)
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
    if exact_on and repeatable(req):
        gw.exact_cache.put(exact_key(req, _policy_label(gw, ctx.app)), response, now)
    if semantic_on and run.semantic is not None:
        scope, text, vector = run.semantic
        gw.semantic_cache.put(scope, SemanticEntry(req.request_id, text, vector, response, now))
