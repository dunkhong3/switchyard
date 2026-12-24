"""The adapter for every OpenAI-compatible host, shaped by a profile (design section 6.6).

A backend over plain HTTP gets several `httpx.AsyncClient`s used in turn, and one over
HTTPS a single client that speaks HTTP/2, which keeps connections alive between calls
without letting any connection pool grow large (ADR 0034). Timeouts for the first token,
idle gaps and the whole attempt are applied by the execution layer around these calls, so
the adapter only sets the connect timeout and maps transport failures onto the typed
upstream errors.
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
from switchyard.providers.errors import OPENAI_PATTERNS, classify
from switchyard.providers.listing import list_models
from switchyard.providers.profiles import Profile, base_root
from switchyard.providers.sse import iter_sse
from switchyard.providers.translate.anthropic_messages import close_objects
from switchyard.providers.translate.openai_chat import render_messages, render_request
from switchyard.providers.translate.openai_response import OpenAIChunkParser, parse_response
from switchyard.providers.translate.schemas import require_every_property


def _strict_schema(body: dict[str, Any]) -> list[str]:
    """Make a strict JSON schema one that OpenAI accepts, and name what that took.

    Strict structured output refuses a schema unless every object in it sets
    `additionalProperties` to false and lists every property as required, while
    clients, like our own synthetic JSON family, often do neither. Both changes
    leave every answer that fits the new schema valid under the client's own.
    """
    fmt = body.get("response_format")
    spec = fmt.get("json_schema") if isinstance(fmt, dict) else None
    if not isinstance(spec, dict) or not spec.get("strict") or "schema" not in spec:
        return []
    spec["schema"], was_open = close_objects(spec["schema"])
    spec["schema"], was_optional = require_every_property(spec["schema"])
    return [
        n
        for n, done in (("schema_closed", was_open), ("schema_required_all", was_optional))
        if done
    ]


class OpenAICompatAdapter:
    kind: AdapterKind = "openai_compat"

    def __init__(
        self,
        provider_id: str,
        *,
        base_url: str,
        profile: Profile,
        api_key: str | None = None,
        capabilities: Mapping[str, ModelCapabilities] | None = None,
        pass_eval_metadata: bool = False,
        extra_headers: Mapping[str, str] | None = None,
        connect_timeout_s: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.id = provider_id
        self.on_headers: Callable[[str, Mapping[str, str]], None] | None = None
        self.profile = profile
        self.base_url = base_url.rstrip("/")
        self.root_url = base_root(self.base_url)
        self.pass_eval_metadata = pass_eval_metadata
        self._caps = dict(capabilities or {})
        headers = {**profile.extra_headers, **(extra_headers or {})}
        if api_key:
            headers[profile.auth_header] = f"{profile.auth_scheme} {api_key}".strip()
        self._timeout = httpx.Timeout(connect=connect_timeout_s, read=None, write=30.0, pool=30.0)
        self.clients = Clients(
            self.base_url, transport=transport, headers=headers, timeout=self._timeout
        )

    def _body(self, req: ProviderRequest, stream: bool) -> tuple[dict[str, Any], list[str]]:
        body, transforms = render_request(
            req.request,
            model=req.upstream_model,
            max_output_tokens=req.max_output_tokens,
            max_tokens_param=self.profile.max_tokens_param,
            stream=stream,
            include_usage=stream and self.profile.stream_usage,
            metadata=req.eval_metadata if self.pass_eval_metadata and req.eval_metadata else None,
            cache_key=req.cache_plan.cache_key if req.cache_plan else None,
        )
        if not self.profile.sends_cache_key:
            body.pop("prompt_cache_key", None)
        if not self.profile.accepts_seed:
            body.pop("seed", None)
        if not self.profile.accepts_logprobs:
            body.pop("logprobs", None)
            body.pop("top_logprobs", None)
        if not self.profile.cache_control_parts:
            _strip_cache_control(body["messages"])
        if self.profile.strict_schemas:
            transforms += _strict_schema(body)
        if self.capabilities(req.catalog_model).sampling is False:
            # Such a model refuses any temperature or top_p but its default (catalog notes).
            dropped = [k for k in ("temperature", "top_p") if body.pop(k, None) is not None]
            if dropped:
                transforms.append("dropped_sampling_params")
        return body, transforms

    def _transport_error(self, exc: httpx.HTTPError, *, streaming: bool) -> UpstreamError:
        if isinstance(exc, httpx.ConnectTimeout):
            return UpstreamTimeout("connect timed out", phase="connect", backend_id=self.id)
        if isinstance(exc, httpx.TimeoutException):
            return UpstreamTimeout("upstream timed out", phase="attempt", backend_id=self.id)
        if streaming and isinstance(exc, httpx.RemoteProtocolError | httpx.ReadError):
            return StreamInterrupted(f"stream broke: {type(exc).__name__}", backend_id=self.id)
        return UpstreamServerError(f"transport error: {type(exc).__name__}", backend_id=self.id)

    async def complete(self, req: ProviderRequest, deadline: Deadline) -> CanonicalResponse:
        body, transforms = self._body(req, stream=False)
        timeout = httpx.Timeout(
            connect=self._timeout.connect,
            read=max(deadline.remaining(), 0.001),
            write=30.0,
            pool=30.0,
        )
        try:
            resp = await self.clients.next().post(
                f"{self.base_url}/chat/completions",
                content=jsonio.dumps(body),
                headers={"content-type": "application/json", **req.extra_headers},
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
                patterns=OPENAI_PATTERNS,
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
            origin_provider=self.profile.name,
        )
        return with_transforms(response, transforms)

    async def stream(self, req: ProviderRequest, deadline: Deadline) -> AsyncIterator[StreamEvent]:
        body, transforms = self._body(req, stream=True)
        timeout = httpx.Timeout(
            connect=self._timeout.connect,
            read=max(deadline.remaining(), 0.001),
            write=30.0,
            pool=30.0,
        )
        parser = OpenAIChunkParser(catalog_model=req.catalog_model)
        try:
            async with self.clients.next().stream(
                "POST",
                f"{self.base_url}/chat/completions",
                content=jsonio.dumps(body),
                headers={"content-type": "application/json", **req.extra_headers},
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
                        patterns=OPENAI_PATTERNS,
                    )
                done = finished = False
                async for event in iter_sse(resp.aiter_bytes()):
                    if event.data.strip() == "[DONE]":
                        done = True
                        break
                    chunk = jsonio.loads(event.data)
                    if isinstance(chunk, dict) and "error" in chunk:
                        raise StreamInterrupted(
                            f"upstream sent an error mid-stream: {truncate_upstream_body(event.data)}",
                            backend_id=self.id,
                        )
                    for out in parser.parse(chunk):
                        finished = finished or isinstance(out, Finish)
                        yield start_with_transforms(out, transforms)
                if not done and not finished:
                    raise StreamInterrupted(
                        "stream ended before its final chunk", backend_id=self.id
                    )
        except httpx.HTTPError as exc:
            raise self._transport_error(exc, streaming=True) from exc

    def _observe(self, req: ProviderRequest, headers: Mapping[str, str]) -> None:
        if self.on_headers is not None:
            self.on_headers(req.catalog_model, headers)

    async def health(self) -> HealthStatus:
        path = (
            f"{self.root_url}{self.profile.health_path}"
            if self.profile.health_path
            else f"{self.base_url}/models"
        )
        try:
            resp = await self.clients.next().get(path, timeout=httpx.Timeout(5.0))
        except httpx.HTTPError as exc:
            return HealthStatus(ok=False, detail=type(exc).__name__)
        return HealthStatus(ok=resp.status_code < 400, detail=f"status {resp.status_code}")

    async def models(self) -> dict[str, date | None]:
        """Every model that the server lists, with the day it was made when the list says so."""
        return await list_models(
            self.clients,
            f"{self.base_url}/models",
            cursor="after",
            backend_id=self.id,
            patterns=OPENAI_PATTERNS,
        )

    def capabilities(self, model: str) -> ModelCapabilities:
        return self._caps.get(model, ModelCapabilities())

    async def count_tokens(self, req: ProviderRequest) -> int | None:
        if not self.profile.tokenize_path:
            return None
        messages, _ = render_messages(req.request)
        try:
            resp = await self.clients.next().post(
                f"{self.root_url}{self.profile.tokenize_path}",
                json={"model": req.upstream_model, "messages": messages},
                timeout=httpx.Timeout(10.0),
            )
        except httpx.HTTPError:
            return None
        if resp.status_code >= 400:
            return None
        count = resp.json().get("count")
        return int(count) if isinstance(count, int) else None

    async def aclose(self) -> None:
        await self.clients.aclose()


def _strip_cache_control(messages: list[dict[str, Any]]) -> None:
    """Remove Anthropic-style cache markers from content parts, which most OpenAI hosts reject."""
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    part.pop("cache_control", None)
