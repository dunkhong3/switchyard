"""Turning a request into the ordered list of backends that may serve it.

A request that names a concrete model is pinned to it, and its plan is that
model on every backend that serves it, which is more than one when replicas
are configured (design section 10.6). A routed request's plan is built by
`execution/routing.py` from the same `targets_for` helper, with the chosen
model first and its fallback models after it. The fallback chain of design
section 12.2 walks this list in order.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass

from switchyard.core.config import AppConfig
from switchyard.core.errors import InvalidRequestError, ModelNotAllowed, NotFound
from switchyard.core.types import CanonicalRequest
from switchyard.cost.catalog import CatalogEntry
from switchyard.execution.gateway import Gateway, Principal
from switchyard.providers.base import (
    CachePlan,
    ProviderAdapter,
    ProviderRequest,
    eval_metadata_of,
    strip_eval_metadata,
)

EVAL_APP = "eval"


@dataclass(frozen=True)
class Target:
    model: str
    provider_id: str
    upstream: str
    local: bool
    adapter: ProviderAdapter
    entry: CatalogEntry
    # The request this target sends, when fitting changed it for its window (section 9.2).
    request: CanonicalRequest | None = None
    cache_plan: CachePlan | None = None
    # The kinds of the fitting steps that made `request`, such as 'tool_result_trimmed'.
    transforms: tuple[str, ...] = ()


def resolve_targets(
    gw: Gateway, req: CanonicalRequest, principal: Principal, app: AppConfig
) -> list[Target]:
    model = req.requested_model
    entry = gw.catalog.get(model)
    bindings = [b for b in gw.config.bindings_for(model) if b.enabled and b.provider in gw.adapters]
    if entry is None or not bindings:
        raise NotFound(f"model {model!r} is not available", param="model")
    if not any(fnmatch.fnmatchcase(model, g) for g in principal.allowed_models):
        raise ModelNotAllowed(f"this key may not use {model}", param="model")
    if not any(fnmatch.fnmatchcase(model, g) for g in app.allowed_models):
        raise ModelNotAllowed(f"app {req.app} may not use {model}", param="model")
    if req.params.n != 1:
        raise InvalidRequestError("n greater than 1 is not supported", param="n")
    return targets_for(gw, model)


def targets_for(gw: Gateway, model: str, providers: set[str] | None = None) -> list[Target]:
    """Every enabled backend of a model in config order, or only those in `providers` when given."""
    targets: list[Target] = []
    for binding in gw.config.bindings_for(model):
        provider = gw.config.provider(binding.provider)
        if not binding.enabled or provider is None or provider.id not in gw.adapters:
            continue
        if providers is not None and provider.id not in providers:
            continue
        targets.append(
            Target(
                model=model,
                provider_id=provider.id,
                upstream=binding.upstream or model,
                local=provider.local,
                adapter=gw.adapters[provider.id],
                entry=gw.catalog.with_overrides(model, binding.overrides),
            )
        )
    return targets


def permitted(
    targets: list[Target], sensitivity: str, allowed_providers: Sequence[str] | None
) -> list[Target]:
    """The backends that may take data of a sensitivity, as the router's privacy check allows.

    Private data goes only to local backends, and internal data only to local
    backends or the providers its app allows (design section 16.3).
    """
    if sensitivity == "private":
        return [t for t in targets if t.local]
    if sensitivity == "internal" and allowed_providers is not None:
        return [t for t in targets if t.local or t.provider_id in allowed_providers]
    return targets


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
        cache_plan=target.cache_plan,
    )


def _digest(obj: object) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def session_key(req: CanonicalRequest) -> tuple[str, bool]:
    """The session a request belongs to, and whether the client named it (design section 9.5).

    The order is an explicit `session_id`, then the client's prompt-cache key,
    then a hash of the app, key, system prompt and first user message.
    """
    lease = req.controls.lease_id or ""
    if req.controls.session_id:
        return f"s:{req.app}:{req.controls.session_id}:{lease}", True
    if req.cache_hints.key:
        return f"c:{req.app}:{req.cache_hints.key}:{lease}", True
    first_user = next((m.model_dump(mode="json") for m in req.messages if m.role == "user"), None)
    system = [b.model_dump(mode="json") for b in req.system]
    return f"d:{_digest([req.app, req.key_id, system, first_user])[:24]}:{lease}", False


def fingerprint(req: CanonicalRequest) -> str:
    """A hash of the last two messages and the tools, which is what a looping agent repeats."""
    tail = [m.model_dump(mode="json") for m in req.messages[-2:]]
    tools = [t.model_dump(mode="json") for t in req.tools]
    return _digest([tail, tools])


def request_turns(req: CanonicalRequest) -> int:
    return sum(1 for m in req.messages if m.role == "user")
