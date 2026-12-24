"""The native Anthropic Messages adapter (design section 6.6).

It sends `x-api-key` and `anthropic-version`, adds beta headers only when the
catalog lists them for the model, and renders each request to fit what the
model accepts, which the catalog records as capabilities. We send API version
2026-10-21, the current one, under which sampling parameters are refused, so
they are dropped and recorded as a transform (ADR 0012).
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping
from datetime import date
from typing import Any

import httpx

from switchyard.core import jsonio
from switchyard.core.clients import Clients
from switchyard.core.clock import Deadline
from switchyard.core.errors import (
    StreamInterrupted,
    UpstreamError,
    UpstreamServerError,
    UpstreamTimeout,
)
from switchyard.core.redact import truncate_upstream_body
from switchyard.core.types import CanonicalResponse, Finish, ModelCapabilities, StreamEvent
from switchyard.providers.base import (
    AdapterKind,
    HealthStatus,
    ProviderRequest,
    start_with_transforms,
    with_transforms,
)
from switchyard.providers.errors import ANTHROPIC_PATTERNS, classify
from switchyard.providers.listing import list_models
from switchyard.providers.sse import iter_sse
from switchyard.providers.translate.anthropic_messages import RenderOptions, render_request
from switchyard.providers.translate.anthropic_response import AnthropicEventParser, parse_response

API_VERSION = "2026-10-21"


class AnthropicAdapter:
    kind: AdapterKind = "anthropic"

    def __init__(
        self,
        provider_id: str,
        *,
        base_url: str = "https://api.anthropic.com",
        api_key: str | None = None,
        capabilities: Mapping[str, ModelCapabilities] | None = None,
        beta_headers: Mapping[str, list[str]] | None = None,
        connect_timeout_s: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.id = provider_id
        self.on_headers: Callable[[str, Mapping[str, str]], None] | None = None
        self.base_url = base_url.rstrip("/")
        self._caps = dict(capabilities or {})
        self._betas = dict(beta_headers or {})
        headers = {"anthropic-version": API_VERSION, "content-type": "application/json"}
        if api_key:
            headers["x-api-key"] = api_key
        self._timeout = httpx.Timeout(connect=connect_timeout_s, read=None, write=30.0, pool=30.0)
        self.clients = Clients(
            self.base_url, transport=transport, headers=headers, timeout=self._timeout
        )

    def body(self, req: ProviderRequest, *, stream: bool) -> tuple[dict[str, Any], list[str]]:
        caps = self._caps.get(req.catalog_model, ModelCapabilities())
        plan = req.cache_plan
        top_cache = (
            {"type": "ephemeral", **({"ttl": plan.ttl} if plan.ttl else {})}
            if plan and plan.automatic
            else None
        )
        options = RenderOptions(
            upstream=True,
            capabilities=caps,
            max_tokens=req.max_output_tokens,
            top_level_cache=top_cache,
        )
        request = req.request.model_copy(update={"stream": stream})
        body, transforms = render_request(request, model=req.upstream_model, options=options)
        return body, transforms

    def _headers(self, req: ProviderRequest) -> dict[str, str]:
        headers = dict(req.extra_headers)
        betas = self._betas.get(req.catalog_model)
        if betas:
            headers["anthropic-beta"] = ",".join(betas)
        return headers

    def _transport_error(self, exc: httpx.HTTPError, *, streaming: bool) -> UpstreamError:
        if isinstance(exc, httpx.ConnectTimeout):
            return UpstreamTimeout("connect timed out", phase="connect", backend_id=self.id)
        if isinstance(exc, httpx.TimeoutException):
            return UpstreamTimeout("upstream timed out", phase="attempt", backend_id=self.id)
        if streaming and isinstance(exc, httpx.RemoteProtocolError | httpx.ReadError):
            return StreamInterrupted(f"stream broke: {type(exc).__name__}", backend_id=self.id)
        return UpstreamServerError(f"transport error: {type(exc).__name__}", backend_id=self.id)

    async def complete(self, req: ProviderRequest, deadline: Deadline) -> CanonicalResponse:
        body, transforms = self.body(req, stream=False)
        timeout = httpx.Timeout(
            connect=self._timeout.connect,
            read=max(deadline.remaining(), 0.001),
            write=30.0,
            pool=30.0,
        )
        try:
            resp = await self.clients.next().post(
                f"{self.base_url}/v1/messages",
                content=jsonio.dumps(body),
                headers=self._headers(req),
                timeout=timeout,
            )
        except httpx.HTTPError as exc:
            raise self._transport_error(exc, streaming=False) from exc
        if resp.status_code >= 400:
            raise classify(
                resp.status_code,
                resp.text,
                resp.headers,
                backend_id=self.id,
                patterns=ANTHROPIC_PATTERNS,
            )
        try:
            data = jsonio.loads(resp.content)
        except ValueError as exc:
            raise UpstreamServerError(
                f"bad JSON from upstream: {truncate_upstream_body(resp.text)}", backend_id=self.id
            ) from exc
        response = parse_response(
            data,
            backend_id=self.id,
            catalog_model=req.catalog_model,
            json_tool="json_tool_emulation" in transforms,
        )
        return with_transforms(response, transforms)

    async def stream(self, req: ProviderRequest, deadline: Deadline) -> AsyncIterator[StreamEvent]:
        body, transforms = self.body(req, stream=True)
        timeout = httpx.Timeout(
            connect=self._timeout.connect,
            read=max(deadline.remaining(), 0.001),
            write=30.0,
            pool=30.0,
        )
        parser = AnthropicEventParser(
            catalog_model=req.catalog_model, json_tool="json_tool_emulation" in transforms
        )
        try:
            async with self.clients.next().stream(
                "POST",
                f"{self.base_url}/v1/messages",
                content=jsonio.dumps(body),
                headers=self._headers(req),
                timeout=timeout,
            ) as resp:
                self._observe(req, resp.headers)
                if resp.status_code >= 400:
                    text = (await resp.aread()).decode(errors="replace")
                    raise classify(
                        resp.status_code,
                        text,
                        resp.headers,
                        backend_id=self.id,
                        patterns=ANTHROPIC_PATTERNS,
                    )
                finished = stopped = False
                async for event in iter_sse(resp.aiter_bytes()):
                    data = jsonio.loads(event.data)
                    if not isinstance(data, dict):
                        continue
                    if data.get("type") == "error":
                        error = data.get("error") or {}
                        kind = (
                            str(error.get("type", "api_error"))
                            if isinstance(error, dict)
                            else "api_error"
                        )
                        status = 529 if kind == "overloaded_error" else 500
                        raise classify(
                            status, event.data, {}, backend_id=self.id, patterns=ANTHROPIC_PATTERNS
                        )
                    if data.get("type") == "message_stop":
                        stopped = True
                        break
                    for out in parser.parse(data):
                        finished = finished or isinstance(out, Finish)
                        yield start_with_transforms(out, transforms)
                if not (stopped or finished):
                    raise StreamInterrupted("stream ended before message_stop", backend_id=self.id)
        except httpx.HTTPError as exc:
            raise self._transport_error(exc, streaming=True) from exc

    def _observe(self, req: ProviderRequest, headers: Mapping[str, str]) -> None:
        if self.on_headers is not None:
            self.on_headers(req.catalog_model, headers)

    async def health(self) -> HealthStatus:
        try:
            resp = await self.clients.next().get(
                f"{self.base_url}/v1/models", params={"limit": 1}, timeout=httpx.Timeout(5.0)
            )
        except httpx.HTTPError as exc:
            return HealthStatus(ok=False, detail=type(exc).__name__)
        return HealthStatus(ok=resp.status_code < 400, detail=f"status {resp.status_code}")

    async def models(self) -> dict[str, date | None]:
        """Every model that Anthropic lists, with the day it was released."""
        return await list_models(
            self.clients,
            f"{self.base_url}/v1/models",
            cursor="after_id",
            backend_id=self.id,
            patterns=ANTHROPIC_PATTERNS,
        )

    def capabilities(self, model: str) -> ModelCapabilities:
        return self._caps.get(model, ModelCapabilities())

    async def count_tokens(self, req: ProviderRequest) -> int | None:
        body, _ = self.body(req, stream=False)
        for key in ("max_tokens", "stream", "metadata", "stop_sequences"):
            body.pop(key, None)
        try:
            resp = await self.clients.next().post(
                f"{self.base_url}/v1/messages/count_tokens",
                content=jsonio.dumps(body),
                headers=self._headers(req),
                timeout=httpx.Timeout(10.0),
            )
        except httpx.HTTPError:
            return None
        if resp.status_code >= 400:
            return None
        value = resp.json().get("input_tokens")
        return int(value) if isinstance(value, int) else None

    async def aclose(self) -> None:
        await self.clients.aclose()
