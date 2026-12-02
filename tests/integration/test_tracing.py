"""Spans of a request, read from an in-memory exporter (acceptance check of M14, design section 13.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode

from support.gateway import FAST_PROFILE, gateway_harness
from switchyard.execution.gateway import Wiring
from switchyard.providers.fake.engine import FakeEngine
from switchyard.providers.fake.profile import load_profile
from switchyard.providers.fake.server import create_fake_app
from switchyard.telemetry import semconv

# The example IDs of the W3C trace context specification, not secrets.
CLIENT_TRACE = "0af7651916cd43dd8448eb211c80319c"  # pragma: allowlist secret
CLIENT_SPAN = "b7ad6b7169203331"  # pragma: allowlist secret
TRACEPARENT = f"00-{CLIENT_TRACE}-{CLIENT_SPAN}-01"
BODY = {
    "model": "fake/small",
    "messages": [{"role": "user", "content": "Name a colour."}],
    "max_tokens": 20,
    "temperature": 0,
}


class Recording(httpx.ASGITransport):
    """An ASGI transport that keeps the headers of every request it carries."""

    def __init__(self, app: Any) -> None:
        super().__init__(app=app)
        self.seen: list[httpx.Headers] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request.headers)
        return await super().handle_async_request(request)


def upstream(
    exporter: InMemorySpanExporter | None, *, app_overrides: dict[str, Any] | None = None
) -> tuple[dict[str, Any], Wiring, Recording]:
    transport = Recording(create_fake_app(FakeEngine(load_profile(FAST_PROFILE))))
    overrides: dict[str, Any] = {
        "providers": [
            {
                "id": "fake-local",
                "kind": "openai_compat",
                "profile": "vllm",
                "base_url": "http://fake.test/v1",
                "local": True,
            },
            {"id": "fake-api", "kind": "fake", "profile_file": str(FAST_PROFILE)},
        ],
        "apps": {"default": {"cache": {"exact": False, "semantic": False}}},
    }
    if app_overrides:
        overrides["apps"]["default"].update(app_overrides)
    wiring = Wiring(transports={"fake-local": transport}, span_exporter=exporter)
    return overrides, wiring, transport


def by_name(spans: tuple[ReadableSpan, ...]) -> dict[str, ReadableSpan]:
    return {s.name: s for s in spans}


async def test_a_request_is_a_server_span_with_a_route_child_and_a_client_attempt(
    tmp_path: Path,
) -> None:
    exporter = InMemorySpanExporter()
    # Routed, with only the model behind the recording upstream allowed.
    overrides, wiring, transport = upstream(
        exporter, app_overrides={"allowed_models": ["fake/small"]}
    )
    async with gateway_harness(tmp_path, overrides=overrides, wiring=wiring) as h:
        r = await h.client.post(
            "/v1/chat/completions",
            json={**BODY, "model": "switchyard/auto"},
            headers={"traceparent": TRACEPARENT},
        )
        assert r.status_code == 200, r.text
    spans = by_name(exporter.get_finished_spans())
    request = spans[semconv.SPAN_REQUEST]
    route = spans[semconv.SPAN_ROUTE]
    [attempt] = [s for s in spans.values() if s.kind == SpanKind.CLIENT]
    assert attempt.name.startswith(f"{semconv.OPERATION_CHAT} ")
    # The request joins the client's trace, and the other two are its children.
    assert format(request.context.trace_id, "032x") == CLIENT_TRACE
    assert request.parent is not None
    assert format(request.parent.span_id, "016x") == CLIENT_SPAN
    assert request.kind == SpanKind.SERVER
    assert route.kind == SpanKind.INTERNAL
    assert route.parent is not None
    assert route.parent.span_id == request.context.span_id
    assert attempt.parent is not None
    assert attempt.parent.span_id == request.context.span_id
    attrs = dict(attempt.attributes or {})
    assert attrs[semconv.GEN_AI_OPERATION_NAME] == "chat"
    assert attrs[semconv.GEN_AI_PROVIDER_NAME] == "fake-local"
    assert attrs[semconv.GEN_AI_REQUEST_MODEL] == attempt.name.split(" ", 1)[1]
    assert attrs[semconv.GEN_AI_REQUEST_MAX_TOKENS] == 20
    assert attrs[semconv.GEN_AI_REQUEST_TEMPERATURE] == 0
    assert attrs[semconv.GEN_AI_RESPONSE_MODEL] == "fake/small"
    assert attrs[semconv.GEN_AI_RESPONSE_FINISH_REASONS] in (("stop",), ("length",))
    assert int(attrs[semconv.GEN_AI_USAGE_INPUT_TOKENS]) > 0  # type: ignore[arg-type]
    assert int(attrs[semconv.GEN_AI_USAGE_OUTPUT_TOKENS]) > 0  # type: ignore[arg-type]
    assert attrs[semconv.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 0
    assert attrs[semconv.SERVER_ADDRESS] == "fake.test"
    assert attrs[semconv.SERVER_PORT] == 80
    assert attrs[semconv.SWITCHYARD_CASCADE_STEP] == 0
    assert attrs[semconv.GEN_AI_CONVERSATION_ID]
    assert semconv.GEN_AI_INPUT_MESSAGES not in attrs
    assert attempt.start_time is not None
    assert attempt.end_time is not None
    assert attempt.end_time >= attempt.start_time
    route_attrs = dict(route.attributes or {})
    assert route_attrs[semconv.SWITCHYARD_POLICY] == "balanced"
    assert route_attrs[semconv.SWITCHYARD_DECISION_CHOSEN] == "fake/small"
    assert int(route_attrs[semconv.SWITCHYARD_DECISION_N_CANDIDATES]) >= 1  # type: ignore[arg-type]
    req_attrs = dict(request.attributes or {})
    assert req_attrs[semconv.SWITCHYARD_STATUS] == "ok"
    assert req_attrs[semconv.SWITCHYARD_CACHE] == "miss"
    assert semconv.SWITCHYARD_COST_USD in req_attrs
    # The upstream saw the attempt's own span as its parent.
    [sent] = transport.seen
    assert sent["traceparent"].split("-")[1] == CLIENT_TRACE
    assert sent["traceparent"].split("-")[2] == format(attempt.context.span_id, "016x")


async def test_a_stream_ends_its_spans_with_the_usage_it_reported(tmp_path: Path) -> None:
    exporter = InMemorySpanExporter()
    overrides, wiring, _ = upstream(exporter)
    async with gateway_harness(tmp_path, overrides=overrides, wiring=wiring) as h:
        r = await h.client.post(
            "/v1/chat/completions",
            json={**BODY, "stream": True, "stream_options": {"include_usage": True}},
        )
        assert r.status_code == 200
    spans = exporter.get_finished_spans()
    [attempt] = [s for s in spans if s.kind == SpanKind.CLIENT]
    assert int(dict(attempt.attributes or {})[semconv.GEN_AI_USAGE_OUTPUT_TOKENS]) > 0  # type: ignore[arg-type]
    assert semconv.GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK in dict(attempt.attributes or {})
    [request] = [s for s in spans if s.name == semconv.SPAN_REQUEST]
    assert request.status.status_code != StatusCode.ERROR


async def test_a_failed_request_marks_its_span_with_the_error(tmp_path: Path) -> None:
    exporter = InMemorySpanExporter()
    overrides, wiring, _ = upstream(exporter)
    async with gateway_harness(tmp_path, overrides=overrides, wiring=wiring) as h:
        r = await h.client.post("/v1/chat/completions", json={**BODY, "model": "fake/nothing"})
        assert r.status_code == 404
    [request] = [s for s in exporter.get_finished_spans() if s.name == semconv.SPAN_REQUEST]
    assert request.status.status_code == StatusCode.ERROR
    assert dict(request.attributes or {})[semconv.ERROR_TYPE] == "not_found"


async def test_content_goes_into_spans_only_when_captured_and_never_for_a_private_app(
    tmp_path: Path,
) -> None:
    exporter = InMemorySpanExporter()
    overrides, wiring, _ = upstream(exporter)
    overrides["telemetry"] = {"capture_content": True}
    async with gateway_harness(tmp_path, overrides=overrides, wiring=wiring) as h:
        assert (await h.client.post("/v1/chat/completions", json=BODY)).status_code == 200
    [attempt] = [s for s in exporter.get_finished_spans() if s.kind == SpanKind.CLIENT]
    attrs = dict(attempt.attributes or {})
    assert "Name a colour." in str(attrs[semconv.GEN_AI_INPUT_MESSAGES])
    assert semconv.GEN_AI_OUTPUT_MESSAGES in attrs

    private = InMemorySpanExporter()
    overrides, wiring, _ = upstream(private, app_overrides={"sensitivity": "private"})
    overrides["telemetry"] = {"capture_content": True}
    async with gateway_harness(tmp_path / "p", overrides=overrides, wiring=wiring) as h:
        assert (await h.client.post("/v1/chat/completions", json=BODY)).status_code == 200
    [attempt] = [s for s in private.get_finished_spans() if s.kind == SpanKind.CLIENT]
    assert semconv.GEN_AI_INPUT_MESSAGES not in dict(attempt.attributes or {})


async def test_with_tracing_off_the_client_trace_still_reaches_the_upstream(
    tmp_path: Path,
) -> None:
    overrides, wiring, transport = upstream(None)
    async with gateway_harness(tmp_path, overrides=overrides, wiring=wiring) as h:
        r = await h.client.post(
            "/v1/chat/completions", json=BODY, headers={"traceparent": TRACEPARENT}
        )
        assert r.status_code == 200
    assert transport.seen[0]["traceparent"] == TRACEPARENT
