"""The in-process fake provider, an adapter that calls the fake engine without any HTTP.

Unit and integration tests bind fake models to it so they can run thousands
of requests in a second, while `make smoke` uses the fake server instead so
requests cross real HTTP. Capabilities come from the catalog, as they do for
real providers.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from datetime import date

from switchyard.core.clock import Deadline
from switchyard.core.types import (
    CanonicalResponse,
    ModelCapabilities,
    StreamEvent,
    StreamStart,
)
from switchyard.providers.base import AdapterKind, HealthStatus, ProviderRequest
from switchyard.providers.fake.answers import prompt_tokens
from switchyard.providers.fake.engine import FakeEngine


class FakeProvider:
    kind: AdapterKind = "fake"

    def __init__(
        self,
        provider_id: str,
        engine: FakeEngine,
        capabilities: Mapping[str, ModelCapabilities] | None = None,
    ) -> None:
        self.id = provider_id
        self.engine = engine
        self._caps = dict(capabilities or {})

    async def complete(self, req: ProviderRequest, deadline: Deadline) -> CanonicalResponse:
        resp = await self.engine.complete(
            req.request,
            req.upstream_model,
            req.eval_metadata,
            max_output_tokens=req.max_output_tokens,
        )
        return resp.model_copy(update={"backend_id": self.id, "model": req.catalog_model})

    async def stream(self, req: ProviderRequest, deadline: Deadline) -> AsyncIterator[StreamEvent]:
        async for event in self.engine.stream(
            req.request,
            req.upstream_model,
            req.eval_metadata,
            max_output_tokens=req.max_output_tokens,
        ):
            if isinstance(event, StreamStart):
                yield event.model_copy(update={"model": req.catalog_model})
            else:
                yield event

    async def health(self) -> HealthStatus:
        return HealthStatus(ok=True, detail="in-process fake")

    async def models(self) -> dict[str, date | None]:
        return {name: model.created for name, model in self.engine.profile.models.items()}

    def capabilities(self, model: str) -> ModelCapabilities:
        return self._caps.get(model, ModelCapabilities())

    async def count_tokens(self, req: ProviderRequest) -> int | None:
        return prompt_tokens(req.request)

    async def aclose(self) -> None:
        return None
