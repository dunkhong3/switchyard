"""The fake server, an OpenAI-compatible HTTP backend that looks like vLLM from outside.

It serves `/v1/chat/completions` (streaming and not), `/v1/models`,
`/health`, `/tokenize`, `/metrics` with vLLM's metric names, and the sleep
endpoints `/sleep`, `/wake_up` and `/is_sleeping`, all on top of the same
fake engine the in-process provider uses (design section 10.7). Injected
failures come back as real HTTP errors, a 429 with `Retry-After`, a 500, or a
stream that ends before its final chunk. It also takes `/v1/traces`, which
vLLM does not serve, because it stands in for a trace collector. That route
accepts an OTLP export of spans, which is OpenTelemetry's wire format, drops
it and counts the exports and bytes in `/metrics`, so a benchmark's traced
gateway has somewhere to send its spans (experiment E1).
"""

from __future__ import annotations

import itertools
import time
from collections.abc import AsyncIterator
from datetime import UTC, date, datetime
from typing import Any, cast

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse

from switchyard.core.errors import (
    InvalidRequestError,
    Overloaded,
    RateLimited,
    StreamInterrupted,
    UpstreamError,
)
from switchyard.core.types import StreamEvent
from switchyard.providers.base import EVAL_METADATA_KEYS
from switchyard.providers.fake.answers import prompt_tokens
from switchyard.providers.fake.engine import FakeEngine
from switchyard.providers.translate import anthropic_messages, anthropic_response
from switchyard.providers.translate.openai_chat import parse_messages, parse_request
from switchyard.providers.translate.openai_response import OpenAIStreamEncoder, render_response

_BUCKETS = (0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)


def _error(
    status: int, message: str, kind: str, headers: dict[str, str] | None = None
) -> JSONResponse:
    body = {"error": {"message": message, "type": kind, "param": None, "code": status}}
    return JSONResponse(body, status_code=status, headers=headers)


def _upstream_error_response(exc: UpstreamError) -> JSONResponse:
    if isinstance(exc, RateLimited):
        retry = str(int(exc.retry_after_s or 1))
        return _error(429, exc.message, "rate_limit_error", {"retry-after": retry})
    if isinstance(exc, Overloaded):
        return _error(503, exc.message, "overloaded")
    return _error(500, exc.message, "server_error")


def _anthropic_error(
    status: int, message: str, kind: str, headers: dict[str, str] | None = None
) -> JSONResponse:
    body = {"type": "error", "error": {"type": kind, "message": message}}
    return JSONResponse(body, status_code=status, headers=headers)


def _anthropic_upstream_error(exc: UpstreamError) -> JSONResponse:
    if isinstance(exc, RateLimited):
        retry = str(int(exc.retry_after_s or 1))
        return _anthropic_error(429, exc.message, "rate_limit_error", {"retry-after": retry})
    if isinstance(exc, Overloaded):
        return _anthropic_error(529, exc.message, "overloaded_error")
    return _anthropic_error(500, exc.message, "api_error")


def _histogram(name: str, label: str, samples: list[float]) -> list[str]:
    lines = [f"# TYPE {name} histogram"]
    for bound in _BUCKETS:
        count = sum(1 for s in samples if s <= bound)
        lines.append(f'{name}_bucket{{{label},le="{bound}"}} {count}')
    lines.append(f'{name}_bucket{{{label},le="+Inf"}} {len(samples)}')
    lines.append(f"{name}_sum{{{label}}} {sum(samples)}")
    lines.append(f"{name}_count{{{label}}} {len(samples)}")
    return lines


def metrics_text(engine: FakeEngine) -> str:
    lines: list[str] = []
    for model, state in engine.state.items():
        label = f'model_name="{model}"'
        lines += [
            f"vllm:num_requests_running{{{label}}} {state.running}",
            f"vllm:num_requests_waiting{{{label}}} {state.waiting}",
            f"vllm:kv_cache_usage_perc{{{label}}} {engine.kv_usage(model)}",
            f"vllm:prefix_cache_queries_total{{{label}}} {state.prefix_queries}",
            f"vllm:prefix_cache_hits_total{{{label}}} {state.prefix_hits}",
            f"vllm:num_preemptions_total{{{label}}} {state.preemptions}",
            f'vllm:engine_sleep_state{{{label},sleep_state="awake"}} {0 if state.asleep else 1}',
            f'vllm:engine_sleep_state{{{label},sleep_state="weights_offloaded"}} {1 if state.asleep else 0}',
        ]
        lines += _histogram("vllm:time_to_first_token_seconds", label, state.ttft_samples[-1000:])
        lines += _histogram("vllm:request_queue_time_seconds", label, state.queue_samples[-1000:])
        lines += _histogram("vllm:inter_token_latency_seconds", label, state.itl_samples[-1000:])
    return "\n".join(lines) + "\n"


TRACE_EXPORTS = "fake_trace_exports_total"
TRACE_BYTES = "fake_trace_export_bytes_total"


def trace_metrics(received: dict[str, int]) -> str:
    """The OTLP exports and bytes `/v1/traces` has taken, as Prometheus counters."""
    return f"{TRACE_EXPORTS} {received['exports']}\n{TRACE_BYTES} {received['bytes']}\n"


def _listed(name: str, created: date | None) -> dict[str, Any]:
    """A model as both OpenAI and Anthropic list one, because one server plays either of them."""
    model: dict[str, Any] = {"id": name, "object": "model", "type": "model", "owned_by": "fake"}
    if created is not None:
        moment = datetime(created.year, created.month, created.day, tzinfo=UTC)
        model |= {"created": int(moment.timestamp()), "created_at": moment.isoformat()}
    return model


def create_fake_app(engine: FakeEngine, *, context_window: int = 32_768) -> FastAPI:
    app = FastAPI(title="switchyard fake backend")
    counter = itertools.count(1)
    received = {"exports": 0, "bytes": 0}

    @app.post("/v1/chat/completions", response_model=None)
    async def chat(request: Request) -> Response:
        body = cast(dict[str, Any], await request.json())
        metadata = cast(dict[str, Any], body.get("metadata") or {})
        meta = {k: str(v) for k, v in metadata.items() if k in EVAL_METADATA_KEYS}
        try:
            req = parse_request(
                body,
                request_id=f"fake-req-{next(counter)}",
                received_at=datetime.now(UTC),
                strict=False,
            )
        except InvalidRequestError as exc:
            return _error(400, exc.message, "invalid_request_error")
        model = str(body["model"])
        try:
            engine.model(model)
        except UpstreamError:
            return _error(404, f"model {model} is not served here", "not_found_error")
        limit = req.params.max_output_tokens
        created = int(time.time())
        if not req.stream:
            try:
                resp = await engine.complete(req, model, meta, max_output_tokens=limit)
            except UpstreamError as exc:
                return _upstream_error_response(exc)
            return JSONResponse(
                render_response(resp, response_id=resp.id, created=created, include_reasoning=True)
            )

        stream = engine.stream(req, model, meta, max_output_tokens=limit)
        try:
            first = await anext(stream)
        except UpstreamError as exc:
            return _upstream_error_response(exc)
        encoder = OpenAIStreamEncoder(
            response_id=getattr(first, "id", "fake"),
            model=model,
            created=created,
            include_usage=req.stream_include_usage,
            include_reasoning=True,
        )

        async def body_iter(first_event: StreamEvent) -> AsyncIterator[bytes]:
            for chunk in encoder.encode(first_event):
                yield chunk
            try:
                async for event in stream:
                    for chunk in encoder.encode(event):
                        yield chunk
            except StreamInterrupted:
                return
            yield encoder.done()

        return StreamingResponse(body_iter(first), media_type="text/event-stream")

    @app.post("/v1/messages", response_model=None)
    async def messages(request: Request) -> Response:
        # vLLM serves the Anthropic Messages format too, and so does the fake,
        # which lets the native Anthropic adapter run against real HTTP.
        body = cast(dict[str, Any], await request.json())
        metadata = cast(dict[str, Any], body.pop("metadata", None) or {})
        meta = {k: str(v) for k, v in metadata.items() if k in EVAL_METADATA_KEYS}
        try:
            req = anthropic_messages.parse_request(
                body,
                request_id=f"fake-req-{next(counter)}",
                received_at=datetime.now(UTC),
                strict=False,
            )
        except InvalidRequestError as exc:
            return _anthropic_error(400, exc.message, "invalid_request_error")
        model = str(body["model"])
        try:
            engine.model(model)
        except UpstreamError:
            return _anthropic_error(404, f"model {model} is not served here", "not_found_error")
        if not req.stream:
            try:
                resp = await engine.complete(
                    req, model, meta, max_output_tokens=req.params.max_output_tokens
                )
            except UpstreamError as exc:
                return _anthropic_upstream_error(exc)
            return JSONResponse(anthropic_response.render_response(resp, response_id=resp.id))
        stream = engine.stream(req, model, meta, max_output_tokens=req.params.max_output_tokens)
        try:
            first = await anext(stream)
        except UpstreamError as exc:
            return _anthropic_upstream_error(exc)
        encoder = anthropic_response.AnthropicStreamEncoder(
            response_id=getattr(first, "id", "fake"),
            model=model,
            input_estimate=prompt_tokens(req),
            origin_provider="fake",
        )

        async def body_iter(first_event: StreamEvent) -> AsyncIterator[bytes]:
            for chunk in encoder.encode(first_event):
                yield chunk
            try:
                async for event in stream:
                    for chunk in encoder.encode(event):
                        yield chunk
            except StreamInterrupted:
                return
            for chunk in encoder.end():
                yield chunk

        return StreamingResponse(body_iter(first), media_type="text/event-stream")

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request) -> dict[str, int]:
        body = cast(dict[str, Any], await request.json())
        body.setdefault("max_tokens", 1)
        req = anthropic_messages.parse_request(
            body, request_id="count", received_at=datetime.now(UTC), strict=False
        )
        return {"input_tokens": prompt_tokens(req)}

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [_listed(name, m.created) for name, m in engine.profile.models.items()],
            "has_more": False,
        }

    @app.get("/health")
    async def health() -> Response:
        return Response(status_code=200)

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        return PlainTextResponse(
            metrics_text(engine) + trace_metrics(received), media_type="text/plain; version=0.0.4"
        )

    @app.post("/v1/traces")
    async def traces(request: Request) -> Response:
        received["exports"] += 1
        received["bytes"] += len(await request.body())
        return Response(status_code=200, media_type="application/x-protobuf")

    @app.post("/tokenize")
    async def tokenize(request: Request) -> dict[str, Any]:
        body = cast(dict[str, Any], await request.json())
        if "messages" in body:
            system, messages = parse_messages(body["messages"], strict=False)
            req = parse_request(
                {"model": body.get("model", "fake"), "messages": body["messages"]},
                request_id="tokenize",
                received_at=datetime.now(UTC),
                strict=False,
            )
            del system, messages
            count = prompt_tokens(req)
        else:
            prompt = str(body.get("prompt", ""))
            count = max(1, -(-len(prompt) // 4)) if prompt else 0
        return {"count": count, "max_model_len": context_window, "tokens": list(range(count))}

    @app.post("/sleep")
    async def sleep(level: int = 1) -> Response:
        del level
        await engine.sleep_model()
        return Response(status_code=200)

    @app.post("/wake_up")
    async def wake_up() -> Response:
        await engine.wake_model()
        return Response(status_code=200)

    @app.get("/is_sleeping")
    async def is_sleeping() -> dict[str, bool]:
        return {"is_sleeping": any(s.asleep for s in engine.state.values())}

    return app
