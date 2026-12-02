"""Traces over OpenTelemetry, which is the open standard for traces and metrics (design section 13.3).

Each request is a SERVER span with an INTERNAL child for routing and one
CLIENT child for each upstream attempt, and every name comes from `semconv`.
Each gateway owns its own tracer provider, as it owns its own metrics
registry, so tests can build many gateways in one process and read each one's
spans from an in-memory exporter, which keeps finished spans in a list.
Sampling is parent-based, which means a request whose client sent a sampled
`traceparent` header is always traced and any other request is traced at
`sample_ratio`. A client's `traceparent` and `tracestate` are the W3C trace
context headers, so the request span joins the client's trace, and each
attempt sends its own span's context upstream. With tracing off the gateway
makes no spans, but it still passes a client's trace headers upstream
unchanged, so an instrumented agent's trace reaches the model server anyway.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from switchyard.core.config import TracingConfig
from switchyard.telemetry import semconv

TRACE_HEADERS = ("traceparent", "tracestate")
_PROPAGATOR = TraceContextTextMapPropagator()


def trace_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """The W3C trace context headers a client sent, which is all of a request's headers a trace reads."""
    return {name: headers[name] for name in TRACE_HEADERS if name in headers}


class Tracing:
    def __init__(self, config: TracingConfig, exporter: SpanExporter | None = None) -> None:
        self.enabled = config.enabled or exporter is not None
        self.provider: TracerProvider | None = None
        if not self.enabled:
            self.tracer: trace.Tracer = trace.NoOpTracer()
            return
        self.provider = TracerProvider(
            resource=Resource.create({"service.name": "switchyard"}),
            sampler=ParentBased(TraceIdRatioBased(config.sample_ratio)),
        )
        if exporter is not None:
            self.provider.add_span_processor(SimpleSpanProcessor(exporter))
        elif config.otlp_endpoint:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            self.provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=config.otlp_endpoint))
            )
        self.tracer = self.provider.get_tracer("switchyard")

    def request_span(self, client_headers: Mapping[str, str], attributes: dict[str, Any]) -> Span:
        """A request's SERVER span, a child of the client's span when the client sent one."""
        parent = _PROPAGATOR.extract(dict(client_headers))
        return self.tracer.start_span(
            semconv.SPAN_REQUEST, context=parent, kind=SpanKind.SERVER, attributes=attributes
        )

    @contextmanager
    def route_span(self, parent: Span | None) -> Iterator[Span]:
        context = trace.set_span_in_context(parent) if parent is not None else None
        with self.tracer.start_as_current_span(
            semconv.SPAN_ROUTE, context=context, kind=SpanKind.INTERNAL
        ) as span:
            yield span

    def attempt_span(
        self, parent: Span, model: str, attributes: dict[str, Any], start_ns: int
    ) -> Span:
        return self.tracer.start_span(
            semconv.attempt_span_name(semconv.OPERATION_CHAT, model),
            context=trace.set_span_in_context(parent),
            kind=SpanKind.CLIENT,
            attributes=attributes,
            start_time=start_ns,
        )

    def upstream_headers(self, span: Span, client_headers: Mapping[str, str]) -> dict[str, str]:
        """The trace headers an attempt sends upstream, which carry its own span when it has one."""
        if not span.get_span_context().is_valid:
            return dict(client_headers)
        carrier: dict[str, str] = {}
        _PROPAGATOR.inject(carrier, context=trace.set_span_in_context(span, Context()))
        return carrier

    def shutdown(self) -> None:
        if self.provider is not None:
            self.provider.shutdown()


def mark_error(span: Span, error_type: str) -> None:
    span.set_attribute(semconv.ERROR_TYPE, error_type)
    span.set_status(Status(StatusCode.ERROR))
