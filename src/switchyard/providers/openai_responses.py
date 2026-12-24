"""The adapter for OpenAI's Responses API, which OpenAI's GPT-6 models need for tools (ADR 0028).

It shares the connection pool, authentication, timeouts and health check of
the adapter for OpenAI-compatible hosts, and differs in the path it posts to,
the body it sends and the answers and events it reads, which the translator in
`translate/openai_responses.py` handles. Errors come back in the same shape as
from Chat Completions, so the same pattern table classifies them.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx

from switchyard.core import jsonio
from switchyard.core.clock import Deadline
from switchyard.core.errors import StreamInterrupted, UpstreamServerError
from switchyard.core.redact import truncate_upstream_body
from switchyard.core.types import CanonicalResponse, StreamEvent
from switchyard.providers.base import (
    AdapterKind,
    ProviderRequest,
    start_with_transforms,
    with_transforms,
)
from switchyard.providers.errors import OPENAI_PATTERNS, classify
from switchyard.providers.openai_compat import OpenAICompatAdapter
from switchyard.providers.sse import iter_sse
from switchyard.providers.translate.openai_responses import (
    ResponsesEventParser,
    parse_response,
    render_request,
)

# Stream events that end a response without an answer.
FAILED_EVENTS = ("error", "response.failed")


class OpenAIResponsesAdapter(OpenAICompatAdapter):
    kind: AdapterKind = "openai_responses"

    def _body(self, req: ProviderRequest, stream: bool) -> tuple[dict[str, Any], list[str]]:
        capabilities = self.capabilities(req.catalog_model)
        return render_request(
            req.request,
            model=req.upstream_model,
            max_output_tokens=req.max_output_tokens,
            stream=stream,
            sampling=capabilities.sampling is not False,
            reasoning_off=capabilities.reasoning_off is not None,
            metadata=req.eval_metadata if self.pass_eval_metadata and req.eval_metadata else None,
            cache_key=req.cache_plan.cache_key if req.cache_plan else None,
        )

    def _timeout_for(self, deadline: Deadline) -> httpx.Timeout:
        return httpx.Timeout(
            connect=self._timeout.connect,
            read=max(deadline.remaining(), 0.001),
            write=30.0,
            pool=30.0,
        )

    async def complete(self, req: ProviderRequest, deadline: Deadline) -> CanonicalResponse:
        body, transforms = self._body(req, stream=False)
        try:
            resp = await self.clients.next().post(
                f"{self.base_url}/responses",
                content=jsonio.dumps(body),
                headers={"content-type": "application/json", **req.extra_headers},
                timeout=self._timeout_for(deadline),
            )
        except httpx.HTTPError as exc:
            raise self._transport_error(exc, streaming=False) from exc
        self._observe(req, resp.headers)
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
        if not isinstance(data, dict):
            raise UpstreamServerError(
                "upstream sent a response that is not an object", backend_id=self.id
            )
        if data.get("status") == "failed":
            raise UpstreamServerError(
                f"the response failed: {truncate_upstream_body(resp.text)}", backend_id=self.id
            )
        response = parse_response(
            data,
            backend_id=self.id,
            catalog_model=req.catalog_model,
            stops=req.request.params.stop,
        )
        return with_transforms(response, transforms)

    async def stream(self, req: ProviderRequest, deadline: Deadline) -> AsyncIterator[StreamEvent]:
        body, transforms = self._body(req, stream=True)
        parser = ResponsesEventParser(
            catalog_model=req.catalog_model, stops=req.request.params.stop
        )
        try:
            async with self.clients.next().stream(
                "POST",
                f"{self.base_url}/responses",
                content=jsonio.dumps(body),
                headers={"content-type": "application/json", **req.extra_headers},
                timeout=self._timeout_for(deadline),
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
                async for event in iter_sse(resp.aiter_bytes()):
                    data = jsonio.loads(event.data)
                    if not isinstance(data, dict):
                        continue
                    if data.get("type") in FAILED_EVENTS:
                        raise StreamInterrupted(
                            f"upstream sent an error mid-stream: {truncate_upstream_body(event.data)}",
                            backend_id=self.id,
                        )
                    for out in parser.parse(data):
                        yield start_with_transforms(out, transforms)
                    if parser.done:
                        break
                if not parser.done:
                    raise StreamInterrupted(
                        "stream ended before its final event", backend_id=self.id
                    )
        except httpx.HTTPError as exc:
            raise self._transport_error(exc, streaming=True) from exc

    async def count_tokens(self, req: ProviderRequest) -> int | None:
        return None
