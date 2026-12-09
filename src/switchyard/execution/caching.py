"""Session views and prompt-cache plans for the targets of a request (design sections 7.8, 9.4 and 9.5)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from switchyard.context.cache_plan import TTL_MINUTES, choose_ttl, openai_cache_key
from switchyard.context.sessions import ModelPrefix, Session, rolling_hashes
from switchyard.core.types import CanonicalRequest, TextPart
from switchyard.cost.catalog import CatalogEntry
from switchyard.execution.gateway import Gateway
from switchyard.execution.plan import Target, session_key
from switchyard.providers.base import CachePlan


@dataclass
class SessionView:
    session: Session
    explicit: bool
    hashes: list[str]
    tokens: list[int]
    prefix: dict[str, int] = field(default_factory=lambda: dict[str, int]())
    expected: dict[str, int] = field(default_factory=lambda: dict[str, int]())
    ages: dict[str, float] = field(default_factory=lambda: dict[str, float]())


def provider_kind(gw: Gateway, provider_id: str) -> str:
    provider = gw.config.provider(provider_id)
    if provider is None:
        return "unknown"
    return f"{provider.kind}{'/local' if provider.local else ''}"


def shortest_ttl_s(entry: CatalogEntry) -> float | None:
    if entry.cache.mode != "explicit" or not entry.cache.write_multipliers:
        return None
    return 60.0 * min(TTL_MINUTES.get(t, 5.0) for t in entry.cache.write_multipliers)


def session_view(
    gw: Gateway, req: CanonicalRequest, models: list[tuple[str, CatalogEntry, str]]
) -> SessionView:
    """The session a request belongs to, and how much of its prefix each model probably has cached."""
    key, explicit = session_key(req)
    now = gw.clock.monotonic()
    session = gw.sessions.get(key, req.app, now, explicit=explicit)
    hashes, tokens = rolling_hashes(req)
    view = SessionView(session, explicit, hashes, tokens)
    for model, entry, provider_id in models:
        prefix, sent = session.prefix_tokens(model, hashes)
        if not prefix or sent is None or prefix < (entry.cache.min_cacheable_tokens or 0):
            continue
        age = now - sent
        p = gw.hit_model.p_hit(provider_kind(gw, provider_id), age, shortest_ttl_s(entry))
        view.prefix[model] = prefix
        view.expected[model] = round(p * prefix)
        view.ages[model] = age
    return view


def client_set_cache(req: CanonicalRequest) -> bool:
    if req.cache_hints.top_level_cache_control is not None:
        return True
    return any(
        isinstance(p, TextPart) and p.cache_breakpoint for m in req.messages for p in m.parts
    ) or any(p.cache_breakpoint for b in req.system for p in b.parts)


def plan_for(
    gw: Gateway, req: CanonicalRequest, target: Target, view: SessionView, prompt_tokens: int
) -> CachePlan | None:
    """The cache plan one target sends, which respects any cache control the client set."""
    provider = gw.config.provider(target.provider_id)
    entry = target.entry
    if provider is None or client_set_cache(req) or not gw.app_settings(req.app).cache_plans:
        return None
    rate = view.session.rate_per_minute(gw.clock.monotonic())
    if provider.kind == "anthropic" and entry.cache.mode == "explicit":
        if prompt_tokens < (entry.cache.min_cacheable_tokens or 0):
            return None
        choice = choose_ttl(
            rate,
            float(entry.cache.read_multiplier or 1),
            {k: float(v) for k, v in entry.cache.write_multipliers.items()},
        )
        return CachePlan(automatic=True, ttl=choice.ttl) if choice.ttl else None
    if provider.kind in ("openai_compat", "openai_responses") and entry.cache.mode == "automatic":
        group = (
            view.session.key
            if view.explicit
            else str(req.controls.tags.get("family") or view.session.key)
        )
        return CachePlan(cache_key=openai_cache_key(req.app, group, view.session.turns, rate))
    return None


def with_plans(
    gw: Gateway, req: CanonicalRequest, targets: list[Target], view: SessionView, prompt_tokens: int
) -> list[Target]:
    return [
        replace(t, cache_plan=plan_for(gw, t.request or req, t, view, prompt_tokens))
        for t in targets
    ]


def record_sent(
    gw: Gateway, view: SessionView, target: Target, sent: CanonicalRequest, cached_tokens: int
) -> None:
    """After an answer, remember what went to the model and learn how much of the prefix stayed cached."""
    now = gw.clock.monotonic()
    session = view.session
    if target.model in view.prefix:
        gw.hit_model.observe(
            provider_kind(gw, target.provider_id),
            view.ages[target.model],
            view.prefix[target.model],
            cached_tokens,
        )
    hashes, tokens = rolling_hashes(sent)
    session.models[target.model] = ModelPrefix(now, hashes, tokens)
    session.current_model = target.model
    session.current_family = target.entry.provider_family
    session.turns += 1
    session.last_seen = now
    session.times.append(now)
    gw.sessions.changed(session.key)
