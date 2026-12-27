"""Running a plan's attempts under one deadline, with retries, fallbacks and breakers (design section 12).

Each target in the plan is tried in order. A target whose breaker is open,
whose queue is full or whose rate limit cannot admit the request in time is
skipped with a reason. A failed attempt is retried on the same backend when
its error class allows it, the retry budget has a token and the backoff fits
the deadline, and otherwise the request falls back to the next target when
the class allows that. A stream counts as committed only once its first
token arrives, so every failure before then is retried or falls back
without the client seeing anything (design section 12.7).
"""

from __future__ import annotations

import asyncio
import contextlib
import random
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import TypeVar

from opentelemetry.trace import Span

from switchyard.core.clock import Deadline, utc_iso
from switchyard.core.config import AppConfig, TimeoutSet
from switchyard.core.errors import (
    BudgetExhausted,
    Infeasible,
    NoFeasibleModel,
    RateLimited,
    StreamInterrupted,
    UpstreamError,
    UpstreamTimeout,
    may_fall_back,
    retryable_on_same_backend,
)
from switchyard.core.types import (
    CanonicalRequest,
    CanonicalResponse,
    Finish,
    ReasoningDelta,
    StreamEvent,
    TextDelta,
    ToolCallDelta,
    UsageEvent,
)
from switchyard.cost.estimate import api_cost
from switchyard.execution import spans
from switchyard.execution.costing import estimate_nusd, settle_attempt, worst_case_nusd
from switchyard.execution.gateway import Gateway
from switchyard.execution.plan import Target, provider_request
from switchyard.execution.records import AttemptRecord
from switchyard.execution.replicas import note_sent
from switchyard.governance.budgets import Scope
from switchyard.governance.reservations import Reservation
from switchyard.reliability.hedge import hedged
from switchyard.reliability.retry import retry_delay
from switchyard.reliability.timeouts import next_within

R = TypeVar("R")
FIRST_CONTENT = (TextDelta, ToolCallDelta, ReasoningDelta, Finish, UsageEvent)


@dataclass
class RunCtx:
    gw: Gateway
    req: CanonicalRequest
    app: AppConfig
    deadline: Deadline
    rng: random.Random
    prompt_tokens: int
    attempts: list[AttemptRecord] = field(default_factory=lambda: list[AttemptRecord]())
    upstream_ms: float = 0.0
    reasons: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    # The budgets this request spends from (design section 11.1), None for internal calls.
    scope: Scope | None = None
    # The request's SERVER span and its attempts' CLIENT spans, by attempt
    # number, which internal calls such as compaction do not have.
    span: Span | None = None
    attempt_spans: dict[int, Span] = field(default_factory=lambda: dict[int, Span]())


@dataclass
class OpenStream:
    """A stream that has produced its first token, which is the point where it is committed."""

    target: Target
    attempt: AttemptRecord
    upstream: AsyncIterator[StreamEvent]
    buffered: list[StreamEvent]
    started: float
    backend_load: int = 0
    # Keeps a residency group's backend awake until the stream ends (design section 10.8).
    hold: contextlib.AsyncExitStack | None = None
    # The budget reservation that settles when the stream ends (design section 11.2).
    reservation: Reservation | None = None


def timeouts_for(gw: Gateway, target: Target) -> TimeoutSet:
    return (
        gw.config.reliability.timeouts.local if target.local else gw.config.reliability.timeouts.api
    )


def _new_attempt(ctx: RunCtx, target: Target) -> AttemptRecord:
    attempt = AttemptRecord(
        n=len(ctx.attempts) + 1,
        backend_id=target.provider_id,
        model=target.model,
        started_at=utc_iso(ctx.gw.clock.now()),
    )
    ctx.attempts.append(attempt)
    return attempt


async def close_stream(upstream: AsyncIterator[StreamEvent]) -> None:
    aclose = getattr(upstream, "aclose", None)
    if aclose is not None:
        with contextlib.suppress(Exception):
            await aclose()


async def attempt_complete(ctx: RunCtx, target: Target) -> CanonicalResponse:
    gw = ctx.gw
    preq = provider_request(target.request or ctx.req, target, ctx.app)
    attempt = _new_attempt(ctx, target)
    preq.extra_headers.update(spans.start_attempt(ctx, target, attempt))
    attempt.est_cost_nusd = estimate_nusd(gw, target.request or ctx.req, target)
    budget = min(timeouts_for(gw, target).attempt_s, ctx.deadline.remaining())
    reservation = await reserve_budget(ctx, target, attempt)
    try:
        load = gw.admission.backend_load(target.provider_id)
        gw.admission.backend_enter(target.provider_id)
        note_sent(gw, ctx.req, target)
        t0 = gw.clock.monotonic()
        try:
            try:
                async with asyncio.timeout(budget), gw.serving(target.provider_id):
                    response = await target.adapter.complete(preq, ctx.deadline)
            except TimeoutError as exc:
                raise UpstreamTimeout(
                    "attempt timed out", phase="attempt", backend_id=target.provider_id
                ) from exc
        except (UpstreamError, Infeasible) as exc:
            attempt.status, attempt.error_class = "error", type(exc).__name__
            raise
        finally:
            attempt.total_ms = (gw.clock.monotonic() - t0) * 1000.0
            ctx.upstream_ms += attempt.total_ms
            gw.admission.backend_exit(target.provider_id)
        attempt.usage, attempt.provider_request_id = response.usage, response.provider_request_id
        attempt.ttft_ms = response.timings.ttft_ms
        attempt.transforms = list(response.transforms)
        spans.note_response(ctx, attempt, response)
        settle_attempt(gw, target, attempt, response.usage, load)
        return response
    finally:
        await gw.governance.settle(reservation, attempt.cost_nusd)


def input_only_nusd(ctx: RunCtx, target: Target) -> int:
    """The prompt's cost alone, at full price, for a call that ended before its answer."""
    if target.local or not target.entry.price.priced:
        return 0
    return api_cost(target.entry, input_tokens=ctx.prompt_tokens).total_nusd


async def reserve_budget(ctx: RunCtx, target: Target, attempt: AttemptRecord) -> Reservation | None:
    """Reserve an attempt's worst case against its request's budgets, or rule the target out."""
    if ctx.scope is None:
        return None
    gw = ctx.gw
    provider = gw.config.provider(target.provider_id)
    worst = worst_case_nusd(gw, target.request or ctx.req, ctx.app, ctx.prompt_tokens, target)
    return await gw.governance.reserve(
        f"{ctx.req.request_id}#{attempt.n}",
        ctx.scope,
        worst,
        local=target.local,
        synthetic=provider is not None and provider.kind == "fake",
        exact=gw.tokens.counter(target.model).exact,
    )


async def attempt_open_stream(ctx: RunCtx, target: Target) -> OpenStream:
    gw = ctx.gw
    preq = provider_request(target.request or ctx.req, target, ctx.app)
    attempt = _new_attempt(ctx, target)
    preq.extra_headers.update(spans.start_attempt(ctx, target, attempt))
    attempt.est_cost_nusd = estimate_nusd(gw, target.request or ctx.req, target)
    timeouts = timeouts_for(gw, target)
    ttft_s = timeouts.ttft_reasoning_s if ctx.req.params.reasoning is not None else timeouts.ttft_s
    loop = asyncio.get_running_loop()
    ends = loop.time() + min(ttft_s, ctx.deadline.remaining())
    reservation = await reserve_budget(ctx, target, attempt)
    hold = contextlib.AsyncExitStack()
    await hold.enter_async_context(gw.serving(target.provider_id))
    upstream = target.adapter.stream(preq, ctx.deadline)
    load = gw.admission.backend_load(target.provider_id)
    gw.admission.backend_enter(target.provider_id)
    note_sent(gw, ctx.req, target)
    t0 = gw.clock.monotonic()
    buffered: list[StreamEvent] = []
    try:
        while True:
            event = await next_within(
                upstream, ends - loop.time(), phase="ttft", backend_id=target.provider_id
            )
            buffered.append(event)
            if isinstance(event, FIRST_CONTENT):
                break
    except StopAsyncIteration:
        error = StreamInterrupted(
            "stream ended before its first token", backend_id=target.provider_id
        )
        attempt.status, attempt.error_class = "error", type(error).__name__
        gw.admission.backend_exit(target.provider_id)
        await hold.aclose()
        await gw.governance.settle(reservation, 0)
        raise error from None
    except (UpstreamError, Infeasible, asyncio.CancelledError) as exc:
        # A hedge that lost the race is cancelled here, and it must give back
        # its backend slot and close its upstream just as a failure does.
        cancelled = isinstance(exc, asyncio.CancelledError)
        attempt.status = "cancelled" if cancelled else "error"
        attempt.error_class = None if cancelled else type(exc).__name__
        attempt.total_ms = (gw.clock.monotonic() - t0) * 1000.0
        ctx.upstream_ms += attempt.total_ms
        gw.admission.backend_exit(target.provider_id)
        await close_stream(upstream)
        await hold.aclose()
        # A hedge cancelled before its first token was likely billed for its prompt.
        billed = input_only_nusd(ctx, target) if cancelled else 0
        await gw.governance.settle(reservation, billed)
        raise
    return OpenStream(
        target=target,
        attempt=attempt,
        upstream=upstream,
        buffered=buffered,
        started=t0,
        backend_load=load,
        hold=hold,
        reservation=reservation,
    )


def _hedge_after_s(gw: Gateway, app: AppConfig, target: Target) -> float:
    if app.hedge.after_ms is not None:
        return app.hedge.after_ms / 1000.0
    speed = gw.speeds.get(target.provider_id, target.model)
    p50 = speed.ttft_ms if speed is not None else target.entry.latency_prior.ttft_ms_p50
    return 2.0 * p50 / 1000.0 if p50 else 1.0


def _skip_reason(ctx: RunCtx, target: Target) -> str | None:
    gw = ctx.gw
    if not gw.breaker(target.provider_id, target.model).allow():
        return "unhealthy"
    provider = gw.config.provider(target.provider_id)
    if provider is not None and provider.max_queue is not None:
        capacity = (provider.max_inflight or 64) + provider.max_queue
        if gw.admission.backend_load(target.provider_id) >= capacity:
            return "backend_full"
    within = min(ctx.deadline.remaining(), ctx.app.latency_slo_ms / 1000.0)
    if not gw.limiter(target.provider_id, target.model).admit(ctx.prompt_tokens, within_s=within):
        return "rate_limited"
    return None


def _note_failure(ctx: RunCtx, target: Target, exc: UpstreamError) -> None:
    breaker = ctx.gw.breaker(target.provider_id, target.model)
    if type(exc).counts_against_breaker:
        breaker.record_failure()
    else:
        breaker.release_probe()
    ctx.gw.metrics.breaker_state.labels(target.provider_id, target.model).set(breaker.gauge)


def _note_success(ctx: RunCtx, target: Target) -> None:
    breaker = ctx.gw.breaker(target.provider_id, target.model)
    breaker.record_success()
    ctx.gw.metrics.breaker_state.labels(target.provider_id, target.model).set(breaker.gauge)


async def run_plan[R](
    ctx: RunCtx,
    targets: list[Target],
    attempt_fn: Callable[[RunCtx, Target], Awaitable[R]],
    discard: Callable[[R], Awaitable[None]] | None = None,
) -> tuple[R, Target]:
    """Try targets in order until one answers, following the retry and fallback rules."""
    gw = ctx.gw
    retries = gw.config.reliability.retries
    last_error: UpstreamError | None = None
    order = list(targets)
    if ctx.app.hedge.enabled and len(order) >= 2:
        eligible = [t for t in order if _skip_reason(ctx, t) is None][:2]
        if len(eligible) == 2:
            started: list[Target] = [eligible[0]]

            def second() -> Awaitable[R]:
                started.append(eligible[1])
                return attempt_fn(ctx, eligible[1])

            try:
                result, index = await hedged(
                    lambda: attempt_fn(ctx, eligible[0]),
                    second,
                    _hedge_after_s(gw, ctx.app, eligible[0]),
                    discard,
                )
                _note_success(ctx, eligible[index])
                return result, eligible[index]
            except UpstreamError as exc:
                last_error = exc
            except Infeasible as exc:
                ctx.reasons[f"{eligible[0].provider_id}/{eligible[0].model}"] = exc.reason
            order = [t for t in order if t not in started]
    for target in order:
        label = f"{target.provider_id}/{target.model}"
        reason = _skip_reason(ctx, target)
        if reason is not None:
            ctx.reasons[label] = reason
            continue
        budget = gw.retry_budget(target.provider_id)
        budget.on_request()
        retry = 0
        while True:
            if ctx.deadline.expired():
                raise last_error or UpstreamTimeout(
                    "the request deadline passed", phase="attempt", backend_id=target.provider_id
                )
            try:
                result = await attempt_fn(ctx, target)
            except Infeasible as exc:
                ctx.reasons[label] = exc.reason
                gw.breaker(target.provider_id, target.model).release_probe()
                break
            except UpstreamError as exc:
                last_error = exc
                _note_failure(ctx, target, exc)
                if (
                    retryable_on_same_backend(exc)
                    and retry < retries.max_same_backend
                    and budget.try_spend()
                ):
                    after = exc.retry_after_s if isinstance(exc, RateLimited) else None
                    delay = retry_delay(
                        retry,
                        ctx.rng,
                        retry_after_s=after,
                        remaining_s=ctx.deadline.remaining(),
                        base_ms=retries.base_ms,
                        cap_ms=retries.cap_ms,
                    )
                    if delay is not None:
                        gw.metrics.retries_total.labels(
                            target.provider_id, type(exc).__name__
                        ).inc()
                        await gw.clock.sleep(delay)
                        retry += 1
                        if gw.breaker(target.provider_id, target.model).allow():
                            continue
                if may_fall_back(exc, content_filter_fallback=ctx.app.content_filter_fallback):
                    gw.metrics.fallbacks_total.labels(target.provider_id, type(exc).__name__).inc()
                    ctx.reasons[label] = type(exc).__name__
                    break
                raise
            _note_success(ctx, target)
            return result, target
    if last_error is not None:
        raise last_error
    if ctx.reasons and set(ctx.reasons.values()) == {"budget_exhausted"}:
        # Every backend was ruled out because no budget in scope could cover its worst case.
        raise BudgetExhausted("no backend's call fits the budgets in scope", reasons=ctx.reasons)
    raise NoFeasibleModel("no backend could take this request", reasons=ctx.reasons)
