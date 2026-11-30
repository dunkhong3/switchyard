"""The request pipeline, from a canonical request to an answer, a ledger row and metrics.

Every request first passes the guards, which are admission control, size
limits, the client's rate limits and the loop guard (design sections 12.4,
12.5 and 12.8). Its plan then runs through `execution.attempts` under one
deadline. Every request leaves exactly one ledger row, whatever happened to
it, and errors leave as the typed gateway errors the API layer turns into
HTTP responses.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass

from switchyard.context.tokenizers import HeuristicCounter
from switchyard.core.clock import Deadline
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
    ReasoningPart,
    StreamError,
    StreamEvent,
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
    resolve_targets,
    session_key,
)
from switchyard.execution.records import attempt_row, payload_row, request_row
from switchyard.reliability.admission import check_size
from switchyard.reliability.ratelimit import ClientLimits
from switchyard.reliability.timeouts import next_within, request_deadline_s


@dataclass
class Result:
    response: CanonicalResponse
    headers: dict[str, str]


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


def _headers(req: CanonicalRequest, target: Target | None) -> dict[str, str]:
    headers = {"x-switchyard-request-id": req.request_id, "x-switchyard-cache": "miss"}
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
    pinned = True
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
) -> None:
    ctx = run.ctx
    gw, req = ctx.gw, ctx.req
    total_ms = (gw.clock.monotonic() - run.started) * 1000.0
    usage = response.usage if response else None
    estimate, cost, savings = request_totals(ctx.attempts)
    run.cost_nusd = cost
    gw.ledger.submit(
        "requests",
        request_row(
            req,
            sensitivity=req.controls.sensitivity or ctx.app.sensitivity,
            catalog_version=gw.catalog.version,
            config_hash=gw.config_hash,
            final_model=target.model if target else None,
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
        ),
    )
    for attempt in ctx.attempts:
        gw.ledger.submit("attempts", attempt_row(req.request_id, attempt))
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


async def complete(gw: Gateway, req: CanonicalRequest, principal: Principal) -> Result:
    run = _new_run(gw, req, principal)
    target: Target | None = None
    try:
        _guard(run)
        targets = resolve_targets(gw, req, principal, run.ctx.app)
        response, target = await run_plan(run.ctx, targets, attempt_complete)
        total = sum(a.total_ms or 0.0 for a in run.ctx.attempts)
        response = _stamp_reasoning(
            response.model_copy(
                update={"timings": response.timings.model_copy(update={"total_ms": total})}
            ),
            target,
        )
        _record(run, target=target, response=response, status="ok", http_status=200)
        headers = _headers(req, target)
        if run.cost_nusd is not None:
            headers["x-switchyard-cost-usd"] = format_usd(run.cost_nusd)
        return Result(response=response, headers=headers)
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

    try:
        _guard(run)
        targets = resolve_targets(gw, req, principal, run.ctx.app)
        opened, target = await run_plan(run.ctx, targets, attempt_open_stream, discard)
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
        headers=_headers(ctx.req, target),
        model=target.model,
        events=events(),
        response_id=getattr(opened.buffered[0], "id", "") if opened.buffered else "",
        origin_provider=reasoning_origin(target),
    )
