"""The request pipeline, from a canonical request to an answer, a ledger row and metrics.

M1 serves pinned models only, which means a request names a concrete
catalog model and the router is skipped (design section 5.2). Every request
leaves exactly one ledger row, whatever happened to it, and errors leave as
the typed gateway errors the API layer turns into HTTP responses.
"""

from __future__ import annotations

import asyncio
import fnmatch
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from switchyard.core.clock import Deadline, utc_iso
from switchyard.core.config import AppConfig
from switchyard.core.errors import (
    GatewayError,
    InvalidRequestError,
    ModelNotAllowed,
    NotFound,
    UpstreamError,
    UpstreamFailed,
    UpstreamTimedOut,
    UpstreamTimeout,
)
from switchyard.core.types import (
    CanonicalRequest,
    CanonicalResponse,
    ReasoningPart,
    StreamError,
    StreamEvent,
)
from switchyard.cost.catalog import CatalogEntry
from switchyard.execution.accumulate import StreamAccumulator
from switchyard.execution.gateway import Gateway, Principal
from switchyard.execution.records import AttemptRecord, attempt_row, payload_row, request_row
from switchyard.providers.base import (
    ProviderAdapter,
    ProviderRequest,
    eval_metadata_of,
    strip_eval_metadata,
)
from switchyard.providers.fake.answers import prompt_tokens

EVAL_APP = "eval"


@dataclass(frozen=True)
class Target:
    model: str
    provider_id: str
    upstream: str
    local: bool
    adapter: ProviderAdapter
    entry: CatalogEntry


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
class _Ctx:
    gw: Gateway
    req: CanonicalRequest
    app: AppConfig
    started: float
    attempts: list[AttemptRecord] = field(default_factory=lambda: list[AttemptRecord]())
    upstream_ms: float = 0.0


def resolve_pinned(
    gw: Gateway, req: CanonicalRequest, principal: Principal, app: AppConfig
) -> Target:
    model = req.requested_model
    binding = gw.config.binding(model)
    entry = gw.catalog.get(model)
    if binding is None or not binding.enabled or entry is None:
        raise NotFound(f"model {model!r} is not available", param="model")
    if not any(fnmatch.fnmatchcase(model, g) for g in principal.allowed_models):
        raise ModelNotAllowed(f"this key may not use {model}", param="model")
    if not any(fnmatch.fnmatchcase(model, g) for g in app.allowed_models):
        raise ModelNotAllowed(f"app {req.app} may not use {model}", param="model")
    adapter = gw.adapters.get(binding.provider)
    provider = gw.config.provider(binding.provider)
    if adapter is None or provider is None:
        raise NotFound(f"model {model!r} has no enabled provider", param="model")
    if req.params.n != 1:
        raise InvalidRequestError("n greater than 1 is not supported", param="n")
    return Target(
        model=model,
        provider_id=provider.id,
        upstream=binding.upstream or model,
        local=provider.local,
        adapter=adapter,
        entry=gw.catalog.with_overrides(model, binding.overrides),
    )


def output_limit(req: CanonicalRequest, app: AppConfig, entry: CatalogEntry) -> int:
    """The output cap sent upstream, which always exists so a worst case is real (design section 11.2)."""
    default = (
        app.default_max_output_tokens_reasoning
        if req.params.reasoning
        else app.default_max_output_tokens
    )
    limit = req.params.max_output_tokens if req.params.max_output_tokens is not None else default
    model_max = entry.capabilities.max_output_tokens
    return min(limit, model_max) if model_max else limit


def provider_request(req: CanonicalRequest, target: Target, app: AppConfig) -> ProviderRequest:
    meta = eval_metadata_of(req) if req.app == EVAL_APP else {}
    clean = req.model_copy(update={"metadata": strip_eval_metadata(req.metadata)})
    return ProviderRequest(
        request=clean,
        catalog_model=target.model,
        upstream_model=target.upstream,
        max_output_tokens=output_limit(req, app, target.entry),
        eval_metadata=meta,
    )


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


def _record(
    ctx: _Ctx,
    *,
    target: Target | None,
    response: CanonicalResponse | None,
    status: str,
    http_status: int,
    error_code: str | None = None,
) -> None:
    gw, req = ctx.gw, ctx.req
    now = gw.clock.monotonic()
    total_ms = (now - ctx.started) * 1000.0
    usage = response.usage if response else None
    ledger = gw.ledger
    ledger.submit(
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
        ),
    )
    for attempt in ctx.attempts:
        ledger.submit("attempts", attempt_row(req.request_id, attempt))
    payload = payload_row(req, response, store_content=ctx.app.store_content)
    if payload is not None:
        ledger.submit("payloads", payload)
    model_label = target.model if target else "none"
    location = "local" if target and target.local else "api"
    gw.metrics.requests_total.labels(req.app, req.inbound, model_label, location, status).inc()
    gw.metrics.request_duration.labels(req.app, model_label, str(req.stream).lower()).observe(
        total_ms / 1000.0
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
        total_ms=round(total_ms, 1),
    )


async def complete(gw: Gateway, req: CanonicalRequest, principal: Principal) -> Result:
    app = gw.app_settings(req.app)
    ctx = _Ctx(gw=gw, req=req, app=app, started=gw.clock.monotonic())
    target: Target | None = None
    gw.inflight += 1
    try:
        target = resolve_pinned(gw, req, principal, app)
        preq = provider_request(req, target, app)
        timeouts = (
            gw.config.reliability.timeouts.local
            if target.local
            else gw.config.reliability.timeouts.api
        )
        deadline = Deadline.after(gw.clock, timeouts.attempt_s)
        attempt = AttemptRecord(
            n=1,
            backend_id=target.provider_id,
            model=target.model,
            started_at=utc_iso(gw.clock.now()),
        )
        ctx.attempts.append(attempt)
        t0 = gw.clock.monotonic()
        try:
            async with asyncio.timeout(deadline.remaining()):
                response = await target.adapter.complete(preq, deadline)
        except TimeoutError as exc:
            raise UpstreamTimeout(
                "attempt timed out", phase="attempt", backend_id=target.provider_id
            ) from exc
        finally:
            attempt.total_ms = (gw.clock.monotonic() - t0) * 1000.0
            ctx.upstream_ms += attempt.total_ms
        attempt.usage, attempt.provider_request_id = response.usage, response.provider_request_id
        attempt.ttft_ms = response.timings.ttft_ms
        response = _stamp_reasoning(
            response.model_copy(
                update={
                    "timings": response.timings.model_copy(update={"total_ms": attempt.total_ms})
                }
            ),
            target,
        )
        _record(ctx, target=target, response=response, status="ok", http_status=200)
        return Result(response=response, headers=_headers(req, target))
    except UpstreamError as exc:
        if ctx.attempts:
            ctx.attempts[-1].status, ctx.attempts[-1].error_class = "error", type(exc).__name__
        mapped = _gateway_error(exc)
        _record(
            ctx,
            target=target,
            response=None,
            status="error",
            http_status=mapped.status,
            error_code=mapped.code,
        )
        raise mapped from exc
    except GatewayError as exc:
        _record(
            ctx,
            target=target,
            response=None,
            status="error",
            http_status=exc.status,
            error_code=exc.code,
        )
        raise
    finally:
        gw.inflight -= 1


async def stream(gw: Gateway, req: CanonicalRequest, principal: Principal) -> StreamHandle:
    app = gw.app_settings(req.app)
    ctx = _Ctx(gw=gw, req=req, app=app, started=gw.clock.monotonic())
    target: Target | None = None
    gw.inflight += 1
    try:
        target = resolve_pinned(gw, req, principal, app)
        preq = provider_request(req, target, app)
        timeouts = (
            gw.config.reliability.timeouts.local
            if target.local
            else gw.config.reliability.timeouts.api
        )
        deadline = Deadline.after(gw.clock, timeouts.attempt_s)
        attempt = AttemptRecord(
            n=1,
            backend_id=target.provider_id,
            model=target.model,
            started_at=utc_iso(gw.clock.now()),
        )
        ctx.attempts.append(attempt)
        upstream = target.adapter.stream(preq, deadline)
        t0 = gw.clock.monotonic()
        try:
            async with asyncio.timeout(timeouts.ttft_s):
                first = await anext(upstream)
        except TimeoutError as exc:
            raise UpstreamTimeout(
                "no first event in time", phase="ttft", backend_id=target.provider_id
            ) from exc
    except UpstreamError as exc:
        if ctx.attempts:
            ctx.attempts[-1].status, ctx.attempts[-1].error_class = "error", type(exc).__name__
        mapped = _gateway_error(exc)
        _record(
            ctx,
            target=target,
            response=None,
            status="error",
            http_status=mapped.status,
            error_code=mapped.code,
        )
        gw.inflight -= 1
        raise mapped from exc
    except GatewayError as exc:
        _record(
            ctx,
            target=target,
            response=None,
            status="error",
            http_status=exc.status,
            error_code=exc.code,
        )
        gw.inflight -= 1
        raise

    acc = StreamAccumulator(model=target.model, backend_id=target.provider_id)
    acc.add(first, gw.clock.monotonic())
    bound_target = target

    async def events() -> AsyncIterator[StreamEvent]:
        status, error_code, finished = "ok", None, False
        try:
            yield first
            async for event in upstream:
                acc.add(event, gw.clock.monotonic())
                yield event
            finished = True
        except UpstreamError as exc:
            # Mark the outcome before yielding, because the writer stops
            # reading after an error event and closes this generator there.
            status, error_code, finished = "error", "stream_interrupted", True
            attempt.status, attempt.error_class = "error", type(exc).__name__
            yield StreamError(code="stream_interrupted", message=exc.message)
        finally:
            if not finished:
                status = "cancelled"
            with_cancel = await _close(upstream)
            del with_cancel
            ended = gw.clock.monotonic()
            attempt.total_ms = (ended - t0) * 1000.0
            ctx.upstream_ms += attempt.total_ms
            response = acc.response(
                prompt_estimate=prompt_tokens(req),
                started_at=t0,
                ended_at=ended,
                finish="cancelled" if status == "cancelled" else None,
            )
            attempt.usage, attempt.ttft_ms = response.usage, response.timings.ttft_ms
            attempt.provider_request_id = response.provider_request_id
            _record(
                ctx,
                target=bound_target,
                response=response,
                status=status,
                http_status=200,
                error_code=error_code,
            )
            gw.inflight -= 1

    origin = reasoning_origin(target)
    return StreamHandle(
        headers=_headers(req, target),
        model=target.model,
        events=events(),
        response_id=getattr(first, "id", ""),
        origin_provider=origin,
    )


async def _close(agen: AsyncIterator[StreamEvent]) -> bool:
    aclose = getattr(agen, "aclose", None)
    if aclose is None:
        return False
    try:
        await aclose()
    except (UpstreamError, RuntimeError):
        return False
    return True
