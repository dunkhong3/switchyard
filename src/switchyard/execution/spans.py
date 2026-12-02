"""The spans of one request, filled from what the pipeline already records (design section 13.3).

A request's SERVER span starts when its run starts and ends when the run
ends. Each attempt's CLIENT span starts when the attempt is created, so its
context can travel upstream in the `traceparent` header, and every attempt
span is ended when the run ends, with an end time worked out from the
attempt's own measured duration, because an attempt that failed and was
retried finished long before its request did. Ending them all in one place
means no path through the pipeline, however it fails, leaves a span open.
"""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from switchyard.execution.plan import session_key
from switchyard.telemetry import semconv
from switchyard.telemetry.tracing import mark_error

if TYPE_CHECKING:
    from opentelemetry.trace import Span

    from switchyard.core.types import CanonicalRequest, CanonicalResponse, Usage
    from switchyard.execution.attempts import RunCtx
    from switchyard.execution.gateway import Gateway
    from switchyard.execution.plan import Target
    from switchyard.execution.records import AttemptRecord
    from switchyard.execution.routing import Routed


def captures_content(gw: Gateway, req: CanonicalRequest) -> bool:
    """Whether prompts and answers go into spans, which a private app or request never allows."""
    if not gw.config.telemetry.capture_content:
        return False
    private = "private" in (gw.app_settings(req.app).sensitivity, req.controls.sensitivity)
    return not private


def start_request(gw: Gateway, req: CanonicalRequest) -> Span:
    return gw.tracing.request_span(
        req.trace_context,
        {
            semconv.SWITCHYARD_APP: req.app,
            semconv.GEN_AI_CONVERSATION_ID: session_key(req)[0],
        },
    )


def note_route(span: Span, routed: Routed) -> None:
    """The decision on the routing span, which a pinned request makes without candidates."""
    policy = routed.trace.get("policy") or {}
    if policy.get("name"):
        span.set_attribute(semconv.SWITCHYARD_POLICY, str(policy["name"]))
    if policy.get("version"):
        span.set_attribute(semconv.SWITCHYARD_POLICY_VERSION, str(policy["version"]))
    if routed.decision is not None:
        span.set_attribute(semconv.SWITCHYARD_ROUTER_VERSION, routed.decision.router_label)
        span.set_attribute(semconv.SWITCHYARD_DECISION_CHOSEN, routed.decision.model)
    candidates = routed.trace.get("candidates")
    if isinstance(candidates, list):
        span.set_attribute(semconv.SWITCHYARD_DECISION_N_CANDIDATES, len(candidates))
    elif routed.targets:
        span.set_attribute(semconv.SWITCHYARD_DECISION_CHOSEN, routed.targets[0].model)


def note_request(
    span: Span | None,
    *,
    status: str,
    error_code: str | None,
    cost_nusd: int | None,
    cache: str,
    model: str | None,
) -> None:
    """How a request ended, on its SERVER span, which ends with the run."""
    if span is None:
        return
    span.set_attribute(semconv.SWITCHYARD_STATUS, status)
    span.set_attribute(semconv.SWITCHYARD_CACHE, cache)
    if model:
        span.set_attribute(semconv.SWITCHYARD_DECISION_CHOSEN, model)
    if cost_nusd is not None:
        span.set_attribute(semconv.SWITCHYARD_COST_USD, cost_nusd / 1e9)
    if status == "error":
        mark_error(span, error_code or "error")


def start_attempt(ctx: RunCtx, target: Target, attempt: AttemptRecord) -> dict[str, str]:
    """Open an attempt's CLIENT span and return the trace headers the attempt sends upstream."""
    if ctx.span is None:
        return dict(ctx.req.trace_context)
    gw, req = ctx.gw, target.request or ctx.req
    attrs: dict[str, Any] = {
        semconv.GEN_AI_OPERATION_NAME: semconv.OPERATION_CHAT,
        semconv.GEN_AI_PROVIDER_NAME: target.provider_id,
        semconv.GEN_AI_REQUEST_MODEL: target.upstream,
        semconv.GEN_AI_CONVERSATION_ID: session_key(ctx.req)[0],
    }
    if req.params.max_output_tokens is not None:
        attrs[semconv.GEN_AI_REQUEST_MAX_TOKENS] = req.params.max_output_tokens
    if req.params.temperature is not None:
        attrs[semconv.GEN_AI_REQUEST_TEMPERATURE] = req.params.temperature
    provider = gw.config.provider(target.provider_id)
    if provider is not None and provider.base_url:
        url = urlsplit(provider.base_url)
        if url.hostname:
            attrs[semconv.SERVER_ADDRESS] = url.hostname
            attrs[semconv.SERVER_PORT] = url.port or (443 if url.scheme == "https" else 80)
    if captures_content(gw, ctx.req):
        attrs[semconv.GEN_AI_INPUT_MESSAGES] = json.dumps(
            [m.model_dump(mode="json") for m in req.messages]
        )
    span = gw.tracing.attempt_span(ctx.span, target.upstream, attrs, time.time_ns())
    ctx.attempt_spans[attempt.n] = span
    return gw.tracing.upstream_headers(span, ctx.req.trace_context)


def note_response(ctx: RunCtx, attempt: AttemptRecord, response: CanonicalResponse) -> None:
    """What only the answer knows, set on its attempt's span while the span is still open."""
    span = ctx.attempt_spans.get(attempt.n)
    if span is None:
        return
    span.set_attribute(semconv.GEN_AI_RESPONSE_MODEL, response.model)
    span.set_attribute(semconv.GEN_AI_RESPONSE_FINISH_REASONS, [str(response.finish_reason)])
    if response.provider_request_id:
        span.set_attribute(semconv.GEN_AI_RESPONSE_ID, response.provider_request_id)
    if captures_content(ctx.gw, ctx.req):
        span.set_attribute(
            semconv.GEN_AI_OUTPUT_MESSAGES,
            json.dumps([response.message.model_dump(mode="json")]),
        )


def _usage(span: Span, usage: Usage) -> None:
    span.set_attribute(semconv.GEN_AI_USAGE_INPUT_TOKENS, usage.input_tokens)
    span.set_attribute(semconv.GEN_AI_USAGE_OUTPUT_TOKENS, usage.output_tokens)
    span.set_attribute(semconv.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS, usage.cached_input_tokens)
    span.set_attribute(semconv.GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS, usage.cache_write_tokens)
    span.set_attribute(semconv.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS, usage.reasoning_tokens)


def finish_attempts(ctx: RunCtx) -> None:
    """End every attempt span still open, each at the end of its own measured duration."""
    records = {a.n: a for a in ctx.attempts}
    for n, span in list(ctx.attempt_spans.items()):
        del ctx.attempt_spans[n]
        attempt = records.get(n)
        if attempt is None:
            span.end()
            continue
        span.set_attribute(semconv.SWITCHYARD_CASCADE_STEP, attempt.step)
        if attempt.usage is not None:
            _usage(span, attempt.usage)
        if attempt.ttft_ms is not None:
            span.set_attribute(
                semconv.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK, attempt.ttft_ms / 1000.0
            )
        if attempt.cost_nusd is not None:
            span.set_attribute(semconv.SWITCHYARD_COST_USD, attempt.cost_nusd / 1e9)
        if attempt.status == "error":
            mark_error(span, attempt.error_class or "error")
        elif attempt.status == "cancelled":
            span.set_attribute(semconv.ERROR_TYPE, "cancelled")
        start_ns = getattr(span, "start_time", None)
        if start_ns is not None and attempt.total_ms is not None:
            span.end(end_time=int(start_ns + attempt.total_ms * 1e6))
        else:
            span.end()
