"""Routing a request from the gateway, which gathers the router's inputs and turns its plan into backends.

A request for a concrete model is pinned and skips the router, while a
virtual model such as `switchyard/auto`, or an alias an app maps to one,
is routed (design section 5.2). This module merges the routing controls with
their defaults, in the order body, header, key, app and global (design
section 5.3), copies live state into a snapshot, embeds the routing text off
the event loop when the task classifier needs it, and then calls the pure
`Router.decide`. It also writes the small trace that a pinned request gets,
so `switchyard explain` works for every request.
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field, replace
from typing import Any

from switchyard.context.estimates import with_margin
from switchyard.context.fitter import FitResult, fit
from switchyard.context.sessions import Draw, Session
from switchyard.core.clock import utc_iso
from switchyard.core.config import AppConfig, PolicyConfig
from switchyard.core.errors import (
    ContextTooLong,
    GatewayError,
    InvalidRequestError,
    ModelNotAllowed,
    NotFound,
)
from switchyard.core.rng import request_rng
from switchyard.core.snapshot import BackendState, Snapshot
from switchyard.core.types import CanonicalRequest
from switchyard.cost.catalog import CatalogEntry
from switchyard.cost.estimate import congestion_price, local_rates
from switchyard.execution.caching import SessionView, session_view, with_plans
from switchyard.execution.gateway import Gateway, Principal
from switchyard.execution.plan import (
    Target,
    output_limit,
    permitted,
    resolve_targets,
    targets_for,
)
from switchyard.execution.replicas import order_replicas
from switchyard.execution.roles import LAST, NAME_THEM
from switchyard.governance.budgets import Scope
from switchyard.routing.constraints import Backend, Candidate, Limits
from switchyard.routing.engine import CascadeStep, Decision, DecisionInput, policy_version
from switchyard.routing.escalation import UNFINISHED, Escalation, reasons, trouble
from switchyard.routing.features import prompt_family, routing_text, turn_kind
from switchyard.routing.tasks import TAXONOMY, rule_task
from switchyard.routing.trace import trace_hash
from switchyard.routing.virtual import VIRTUAL_MODELS, all_policies

SENSITIVITY_ORDER = ("public", "internal", "private")
# How many prompts of one session keep their role, the last ones to come first.
PROMPTS_OF_A_SESSION = 20


@dataclass(frozen=True)
class Asked:
    """What a routed request asked for once its alias, if any, is resolved."""

    virtual: str
    policy: str | None
    sensitivity: str | None
    reference_model: str | None
    alias: str | None = None


@dataclass
class Routed:
    targets: list[Target]
    decision: Decision | None
    trace: dict[str, Any]
    trace_hash: str
    snapshot_hash: str
    headers: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    steps: list[tuple[CascadeStep, list[Target]]] = field(
        default_factory=lambda: list[tuple[CascadeStep, list[Target]]]()
    )
    view: SessionView | None = None
    # The routing text's embedding, when routing made one, which the ledger keeps for replay.
    embedding: Any = None

    @property
    def policy_name(self) -> str:
        return str(self.trace["policy"]["name"])

    @property
    def policy_version(self) -> str | None:
        return self.trace["policy"].get("version")

    @property
    def router_version(self) -> str | None:
        router = self.trace.get("router") or {}
        return f"{router['predictor']}@{router['version']}" if router.get("predictor") else None


def reference_for(gw: Gateway, name: str) -> str | None:
    """The concrete model an alias stands for, such as `anthropic/claude-sonnet-5-5` for `claude-sonnet-5-5`."""
    if name in gw.catalog:
        return name
    return next((m for m in sorted(gw.catalog.entries) if m.endswith("/" + name)), None)


def asked(gw: Gateway, req: CanonicalRequest, app: AppConfig) -> Asked | None:
    """What a routed request asked for, or None when it names a concrete model and is pinned."""
    model = req.requested_model
    alias = app.aliases.get(model)
    if alias is not None and alias.target in VIRTUAL_MODELS:
        policy, sensitivity = VIRTUAL_MODELS[alias.target]
        ref = alias.reference_model or reference_for(gw, model)
        return Asked(alias.target, policy, sensitivity, ref, alias=model)
    if model in VIRTUAL_MODELS:
        policy, sensitivity = VIRTUAL_MODELS[model]
        return Asked(model, policy, sensitivity, None)
    return None


def candidates(gw: Gateway, policy: PolicyConfig) -> list[Candidate]:
    """Every enabled model with a live adapter, in config order, narrowed to the policy's own list when it has one."""
    found: dict[str, list[Backend]] = {}
    for binding in gw.config.models:
        provider = gw.config.provider(binding.provider)
        if not binding.enabled or provider is None or provider.id not in gw.adapters:
            continue
        if binding.id not in gw.catalog:
            continue
        if policy.candidates is not None and not any(
            fnmatch.fnmatchcase(binding.id, p) for p in policy.candidates
        ):
            continue
        found.setdefault(binding.id, []).append(Backend(provider.id, provider.local))
    out: list[Candidate] = []
    for model, backends in found.items():
        binding = next(b for b in gw.config.bindings_for(model) if b.enabled)
        entry = gw.catalog.with_overrides(model, binding.overrides)
        out.append(Candidate(model=model, entry=entry, backends=tuple(backends)))
    return out


def sensitivity_of(*levels: str | None) -> str:
    """The highest of the levels given, because a request may raise its sensitivity but never lower it."""
    present = [lvl for lvl in levels if lvl is not None]
    return max(present, key=SENSITIVITY_ORDER.index)


def snapshot_for(
    gw: Gateway,
    policy: PolicyConfig,
    cands: list[Candidate],
    tokens: dict[str, int],
    *,
    app: str = "default",
    scope: Scope | None = None,
) -> Snapshot:
    backends: dict[str, BackendState] = {}
    for c in cands:
        for b in c.backends:
            running, waiting, kv, asleep = (
                gw.backend_load(b.provider_id, c.model) if b.local else (0, 0, 0.0, False)
            )
            prices = (
                local_prices(gw, b.provider_id, c.model, running, waiting, kv)
                if b.local
                else (0.0, 0.0)
            )
            speed = None if b.local else gw.speeds.get(b.provider_id, c.model)
            backends[Snapshot.backend_key(b.provider_id, c.model)] = BackendState(
                breaker=gw.breaker(b.provider_id, c.model).current_state(),
                rate_wait_s=round(gw.limiter(b.provider_id, c.model).wait_s(tokens[c.model]), 6),
                waiting=waiting,
                running=running,
                kv_cache_usage=round(kv, 4),
                asleep=asleep,
                wake_s=round(gw.wake_s(b.provider_id, c.model), 3) if asleep else 0.0,
                gpu_usd_per_s=prices[0],
                wall_usd_per_s=prices[1],
                ttft_ms=speed.ttft_ms if speed is not None else None,
                output_tps=speed.output_tps if speed is not None else None,
            )
    gov = gw.governance
    lam = gov.pacer.lambda_for(app, policy.lambda_.init)
    return Snapshot(
        taken_at=utc_iso(gw.clock.now()),
        lambda_=min(policy.lambda_.max, max(policy.lambda_.min, lam)),
        mu=policy.mu,
        backends=backends,
        token_ratios={c.model: round(gw.tokens.calibrator.ratio(c.model), 6) for c in cands},
        budgets_exhausted=gov.exhausted(scope) if scope is not None else (),
    )


def local_prices(
    gw: Gateway, provider_id: str, model: str, running: int, waiting: int, kv: float
) -> tuple[float, float]:
    """A local backend's price per GPU-second and per wall-clock second, with the congestion price
    of its current queue (design section 8.4)."""
    provider = gw.config.provider(provider_id)
    if provider is None or provider.payment is None:
        return 0.0, 0.0
    fitted = gw.router.local_latency.get(model)
    slots = fitted.max_num_seqs if fitted is not None else (provider.max_inflight or 64)
    congestion = congestion_price(
        gw.config.local.congestion_price.pi0,
        kv_usage=kv,
        running=running,
        waiting=waiting,
        max_num_seqs=slots,
    )
    gpu, wall = local_rates(provider.payment, congestion)
    return round(gpu, 12), round(wall, 12)


def shadow_decide(
    gw: Gateway,
    req: CanonicalRequest,
    name: str,
    inp: DecisionInput,
    snapshot: Snapshot,
    live: Decision,
) -> None:
    """Let every shadow version of the policy decide on the same inputs, and log whether it agrees."""
    stages = gw.governance.stages.get(name)
    if stages is None:
        return
    for version, config in stages.shadows:
        try:
            # A shadow says what it would pick itself, whatever the session drew.
            shadow = gw.router.decide(replace(inp, policy=config, draw=None), snapshot)
            model, cost = shadow.model, shadow_cost(shadow)
        except GatewayError:
            model, cost = None, None
        gw.ledger.submit(
            "shadow_decisions",
            {
                "request_id": req.request_id,
                "policy": name,
                "version": version,
                "chosen_model": model,
                "agrees": int(model == live.model),
                "est_cost_nusd": cost,
                "at": utc_iso(gw.clock.now()),
            },
        )


def shadow_cost(decision: Decision) -> int | None:
    """The chosen model's estimated cost in the decision's trace, in nanodollars."""
    for c in decision.trace.get("candidates", []):
        if c.get("model") == decision.model and c.get("cost_usd") is not None:
            return round(float(c["cost_usd"]) * 1e9)
    return None


async def decide(
    gw: Gateway,
    req: CanonicalRequest,
    principal: Principal,
    app: AppConfig,
    *,
    scope: Scope | None = None,
    exclude: frozenset[str] = frozenset(),
    lease_models: tuple[str, ...] = ("*",),
    unfinished: bool = False,
    spent_usd: float = 0.0,
) -> Routed:
    """Route a request for a virtual model or alias, or pin a request for a concrete one.

    The policy a request uses is its name's live version, or the canary's for
    the canary's share of sessions (design section 11.6), and every shadow
    version decides too without serving. `exclude` leaves models out, which
    is how 'degrade' mode avoids those that would need an approval. With
    `unfinished` the finish check has stopped the request's first answer, so
    it is routed again to the strong model, within what its cost cap leaves
    after `spent_usd`, and the caller holds the session there once that model
    has answered.
    """
    alias = app.aliases.get(req.requested_model)
    if alias is not None and alias.target not in VIRTUAL_MODELS:
        # An alias to a concrete model only renames it, so the request is pinned.
        return pinned(gw, req.model_copy(update={"requested_model": alias.target}), principal, app)
    want = asked(gw, req, app)
    if want is None:
        return pinned(gw, req, principal, app)
    controls = req.controls
    if controls.task is not None and controls.task not in TAXONOMY:
        raise InvalidRequestError(f"unknown task {controls.task!r}", param="switchyard.task")
    if req.params.n != 1:
        raise InvalidRequestError("n greater than 1 is not supported", param="n")
    policies = all_policies(gw.config.policies)
    policy_name = controls.policy or want.policy or app.policy
    policy = policies.get(policy_name)
    if policy is None:
        raise InvalidRequestError(f"unknown policy {policy_name!r}", param="switchyard.policy")
    unit = controls.session_id or req.request_id
    policy, stage = gw.governance.policy_for(policy_name, policy, unit)
    cands = [c for c in candidates(gw, policy) if c.model not in exclude]
    if not cands:
        raise NotFound("no enabled model can be routed to", param="model")
    raw = {c.model: gw.tokens.raw_count(c.model, req) for c in cands}
    view = session_view(gw, req, [(c.model, c.entry, c.backends[0].provider_id) for c in cands])
    exact = frozenset(c.model for c in cands if gw.tokens.counter(c.model).exact)
    reserve = {c.model: output_limit(req, app, c.entry) for c in cands}
    fitted = (
        fit_candidates(gw, req, app, cands, raw, reserve, view)
        if transforms_allowed(req, app)
        else {}
    )
    raw.update({m: f.tokens for m, f in fitted.items()})
    escalation = escalation_for(app, req, view, unfinished=unfinished)
    reference = controls.reference_model or want.reference_model
    floor = controls.quality_floor if controls.quality_floor is not None else app.quality_floor
    margin = controls.quality_margin if controls.quality_margin is not None else app.quality_margin
    cap = controls.max_cost_usd if controls.max_cost_usd is not None else app.max_cost_usd
    emb = None
    classifier = gw.router.classifier
    predictor = gw.router.predictor_for(policy.predictor)
    wants_task_model = (
        classifier.model is not None
        and controls.task is None
        and turn_kind(req) == "user_turn"
        and rule_task(routing_text(req)) is None
    )
    bandit = policy.type == "bandit" and policy.posterior is not None
    if wants_task_model or bandit or getattr(predictor, "needs_embedding", False):
        emb = await gw.embeddings.embed(routing_text(req))
    inp = DecisionInput(
        req=req,
        candidates=tuple(cands),
        raw_tokens=raw,
        exact_tokens=exact,
        limits=Limits(
            sensitivity=sensitivity_of(app.sensitivity, controls.sensitivity, want.sensitivity),
            allowed_providers=tuple(app.allowed_providers)
            if app.allowed_providers is not None
            else None,
            key_models=principal.allowed_models,
            app_models=tuple(app.allowed_models),
            reasoning_required=app.reasoning_required,
            max_cost_usd=max(0.0, cap - spent_usd),
            latency_slo_ms=controls.latency_slo_ms or app.latency_slo_ms,
            budgets=gw.governance.budget_ids(scope)
            if scope is not None
            else tuple(app.budgets) + principal.budget_ids,
            local_only=policy.local_only,
            lease_models=lease_models,
        ),
        policy_name=policy_name,
        policy=policy,
        policies=policies,
        output_reserve=reserve,
        floor=floor,
        floor_source="request" if controls.quality_floor is not None else "app",
        floor_strict=app.floor_strict,
        serving=gw.config.router.serving,
        reference_model=reference,
        quality_margin=margin,
        app_reference=app.reference_model,
        on_no_feasible=app.on_no_feasible,
        task_hint=controls.task,
        role=role_of(gw, req, view.session),
        emb=emb,
        embedder=gw.embeddings.embedder.name,
        predictor=policy.predictor,
        session_model=view.session.current_model,
        session_family=view.session.current_family,
        cached_prefix=view.expected,
        switch_margin=app.switch_margin,
        kappa_consistency=app.kappa_consistency,
        transformed=frozenset(fitted),
        transform_penalty=gw.config.context.transformed_quality_penalty,
        escalation=escalation,
    )
    # Exploration is opt-in for each app and never for private data or a strict floor, and a
    # session draws once, at its first request, and keeps what it drew (section 7.9).
    if app.explore and not app.floor_strict and inp.limits.sensitivity != "private":
        inp = replace(
            inp,
            draw=view.session.draw,
            epsilon=app.exploration.epsilon if view.session.turns == 0 else 0.0,
            max_failures=app.exploration.max_failures,
        )
    snapshot = snapshot_for(gw, policy, cands, raw, app=req.app, scope=scope)
    gw.label_stats.lapse(gw.clock.now().date())
    decision = gw.router.decide(inp, snapshot, request_rng(req.request_id, gw.config.seed))
    if not unfinished:
        shadow_decide(gw, req, policy_name, inp, snapshot, decision)
        if not req.controls.dry_run:
            hold_draw(gw, view.session, decision)
            hold_escalation(gw, view.session, decision)
            if view.session.turns == 0:
                watch_role(gw, req.app, decision)

    def prepared(model: str) -> list[Target]:
        providers = {b.provider_id for b in decision.backends.get(model, ())}
        found = targets_for(gw, model, providers)
        request = fitted[model].request if model in fitted else None
        kinds = tuple(t.kind for t in fitted[model].transforms) if model in fitted else ()
        planned = with_plans(
            gw,
            req,
            [replace(t, request=request, transforms=kinds) for t in found],
            view,
            raw[model],
        )
        return order_replicas(gw, req, planned)

    targets: list[Target] = []
    for model in (decision.model, *decision.fallbacks):
        targets += prepared(model)
    headers = {
        "x-switchyard-policy": decision.policy_label,
        "x-switchyard-router": decision.router_label,
    }
    if decision.degraded:
        headers["x-switchyard-degraded"] = decision.degraded
    escalated = decision.trace.get("escalation") or {}
    if escalated.get("applied"):
        shown = "; ".join(escalated["reasons"])
        headers["x-switchyard-escalated"] = f"held; {shown}" if escalated["held"] else shown
    if stage == "canary":
        # A canary's version is already in the trace, which is hashed and never edited afterwards.
        headers["x-switchyard-policy-stage"] = "canary"
    steps = [(step, prepared(step.model)) for step in decision.steps]
    return Routed(
        targets=targets,
        decision=decision,
        trace=decision.trace,
        trace_hash=decision.trace_hash,
        snapshot_hash=decision.snapshot_hash,
        headers=headers,
        steps=steps,
        view=view,
        embedding=emb,
    )


def role_of(gw: Gateway, req: CanonicalRequest, session: Session) -> str:
    """The role of a request (ADR 0056). Each prompt of a session keeps the role that it had at first
    there, because the labels of a session count for the role that its requests had."""
    prompt = prompt_family(req)
    if (role := session.roles.get(prompt)) is not None:
        return role
    live = not req.controls.dry_run
    found = gw.recognizer.role(
        req, gw.clock.now().date(), labels=gw.label_stats.sessions, live=live
    )
    if live:
        session.roles[prompt] = found.role
        if len(session.roles) > PROMPTS_OF_A_SESSION:
            del session.roles[next(iter(session.roles))]
        gw.sessions.changed(session.key)
        watch_new_roles(gw, req.app, session.key, found.new)
    return found.role


def watch_new_roles(gw: Gateway, app: str, session: str, new: bool) -> None:
    """Report in the log, once a day, and in a metric when too many of an app's last sessions had a
    role never seen before, which the admin pages and the daily summary read from the watch."""
    told = gw.new_roles.observe(app, session, new, gw.clock.now().date().isoformat())
    gw.metrics.new_roles_ratio.labels(app).set(gw.new_roles.apps[app].new / LAST)
    if told is not None:
        gw.log.warning(
            "role.unrecognized", app=app, new_roles=told, sessions=LAST, what_to_do=NAME_THEM
        )


def watch_role(gw: Gateway, app: str, decision: Decision) -> None:
    """Report in the log and in the metrics when a role leaves a model that got worse, which the
    daily summary then reads from the watch (section 7.5)."""
    task, family = decision.features.task, decision.features.prompt_family
    left = gw.roles.observe(
        app, decision, lambda m: gw.prior.record(m, task, family), utc_iso(gw.clock.now())
    )
    if left is None:
        return
    role = {"app": app, "task": task, "prompt_family": family or "", "model": left.model}
    gw.metrics.roles_left_total.labels(**role).inc()
    gw.metrics.role_left_solved_ratio.labels(**role).set(left.solved / left.sessions)
    gw.log.warning(
        "role.left_model",
        **role,
        solved=round(left.solved, 2),
        sessions=round(left.sessions, 2),
        now=left.now,
    )


def note_request(session: Session, req: CanonicalRequest, digest: str) -> None:
    """Count a request that repeats the conversation of the one before it in its session.

    Only a client that asks again for what it already asked is a retry. The
    same request routed twice for an approval keeps its ID, one sent again
    with its approval goes on from where it was held, and the extra answers
    of a request with `n` above one are calls the gateway made itself.
    """
    if session.last_request_id == req.request_id or req.sample_of is not None:
        return
    if digest == session.last_digest and req.controls.approval_id is None:
        session.retries += 1
    session.last_request_id, session.last_digest = req.request_id, digest


def escalation_for(
    app: AppConfig, req: CanonicalRequest, view: SessionView, *, unfinished: bool = False
) -> Escalation | None:
    """Whether a routed request's session moves to the strong model, or stays there, or None.

    A session that moved on an earlier step keeps the model while its hold
    lasts, which is `hold_steps` steps or the rest of the session. Once a
    hold ends, trouble is counted again from that point, so the session
    moves again only on trouble of its own (design section 7.11). It also
    moves when the finish check found its work `unfinished`. A dry run gets
    the same answer and leaves the session as it was.
    """
    cfg, session = app.escalation, view.session
    if not cfg.enabled:
        return None
    live = not req.controls.dry_run
    if live:
        note_request(session, req, view.hashes[-1])
    found = trouble(req, retries=session.retries)
    baseline = session.trouble_baseline
    if session.escalated_to is not None:
        since = session.turns - (session.escalated_at or 0)
        if cfg.hold_steps is None or since < cfg.hold_steps:
            held = tuple(session.escalation_reasons)
            return Escalation(session.escalated_to, held, found, held=True)
        baseline = found.as_dict()
        if live:
            session.escalated_to, session.trouble_baseline = None, baseline
    why = reasons(found.minus(baseline), cfg) + ([UNFINISHED] if unfinished else [])
    return Escalation(cfg.model, tuple(why), found) if why else None


def hold_draw(gw: Gateway, session: Session, decision: Decision) -> None:
    """Keep what the session's first request drew, so its later ones neither draw again nor change
    the model that it tries."""
    if decision.draw is not None and decision.draw != session.draw:
        session.draw = decision.draw
        gw.sessions.changed(session.key)


def hold_escalation(gw: Gateway, session: Session, decision: Decision) -> None:
    """Hold a session on the model it just moved to, from this turn on."""
    found = decision.trace.get("escalation") or {}
    if not found.get("applied") or found.get("held"):
        return
    session.escalated_to = decision.model
    session.escalated_at = session.turns
    session.escalation_reasons = list(found["reasons"])
    session.trouble_baseline = dict(found["signals"])
    if session.draw is not None:
        # A session that got into trouble tries nothing more once its hold ends.
        session.draw = Draw(0.0, ())
    gw.sessions.changed(session.key)


def request_sensitivity(gw: Gateway, req: CanonicalRequest, app: AppConfig) -> str:
    """The highest of the app's sensitivity, the request's own and its virtual model's."""
    want = asked(gw, req, app)
    return sensitivity_of(app.sensitivity, req.controls.sensitivity, want and want.sensitivity)


def pinned(gw: Gateway, req: CanonicalRequest, principal: Principal, app: AppConfig) -> Routed:
    """A pinned request skips the router but still gets a short trace, so every request can be explained.

    It skips the router's privacy check too, so its backends are narrowed to
    those its sensitivity permits here, and a model with none is refused. It
    skips the router's window check as well, so the `fit_pinned` function
    checks the window here instead.
    """
    level = request_sensitivity(gw, req, app)
    found = permitted(resolve_targets(gw, req, principal, app), level, app.allowed_providers)
    if not found:
        raise ModelNotAllowed(
            f"{req.requested_model} has no backend that may take {level} data", param="model"
        )
    view = session_view(gw, req, [(t.model, t.entry, t.provider_id) for t in found])
    raw = gw.tokens.raw_count(req.requested_model, req)
    fitted = fit_pinned(gw, req, app, found[0].entry, raw, view)
    kinds = tuple(t.kind for t in fitted.transforms) if fitted is not None else ()
    if fitted is not None:
        found = [replace(t, request=fitted.request, transforms=kinds) for t in found]
        raw = fitted.tokens
    planned = with_plans(gw, req, found, view, raw)
    targets = order_replicas(gw, req, planned)
    trace: dict[str, Any] = {
        "request_id": req.request_id,
        "policy": {"name": "pinned", "type": "pinned", "version": None},
        "router": None,
        "candidates": [{"model": req.requested_model, "chosen": True}],
        "plan": {"type": "single", "model": req.requested_model, "fallbacks": []},
        "exploration": {"epsilon": 0.0, "propensity": 1.0},
        "transforms": list(kinds),
        "reasons": ["pinned"],
    }
    return Routed(
        targets=targets,
        decision=None,
        trace=trace,
        trace_hash=trace_hash(trace),
        snapshot_hash="",
        headers={"x-switchyard-policy": "pinned"},
        view=view,
    )


__all__ = ["VIRTUAL_MODELS", "Routed", "decide", "policy_version"]


def fit_pinned(
    gw: Gateway,
    req: CanonicalRequest,
    app: AppConfig,
    entry: CatalogEntry,
    raw: int,
    view: SessionView,
) -> FitResult | None:
    """A pinned request fitted into its model's window, or None when it already fits.

    The check counts the prompt and the output limit the gateway sends, which
    is the client's own or the app's default, the same reserve the router
    counts for a routed request, so the two reach the model the same way. A
    request whose prompt and limit fit keeps working, while one that does not
    is fitted when the app allows context transforms and otherwise refused
    before any model is called, instead of failing upstream.
    """
    window = entry.capabilities.context_window
    reserve = output_limit(req, app, entry)
    needed = with_margin(raw) + reserve
    if window is None or needed <= window:
        return None
    if transforms_allowed(req, app):
        counter = gw.tokens.counter(req.requested_model)
        result = fit(
            req,
            count=counter.count_request,
            count_text=counter.count_text,
            window=window,
            reserve=reserve,
            keep_recent_turns=gw.config.context.keep_recent_turns,
            pin_first_user=gw.config.context.pin_first_user,
            checkpoints=gw.compactions.valid(view.session.key, req.messages),
        )
        if result.fits:
            return result
    hint = "lower max_tokens, " if req.params.max_output_tokens else "set a lower max_tokens, "
    raise ContextTooLong(
        f"{req.requested_model} has a window of {window:,} tokens, and this request needs "
        f"about {needed:,}, so shorten it, {hint}or allow context transforms",
        param="messages",
    )


def transforms_allowed(req: CanonicalRequest, app: AppConfig) -> bool:
    allowed = req.controls.allow_context_transform
    return app.allow_context_transform if allowed is None else allowed


def fit_candidates(
    gw: Gateway,
    req: CanonicalRequest,
    app: AppConfig,
    cands: list[Candidate],
    raw: dict[str, int],
    reserve: dict[str, int],
    view: SessionView,
) -> dict[str, FitResult]:
    """Fit the request into each candidate whose window it overflows, using the session's checkpoints."""
    context = gw.config.context
    out: dict[str, FitResult] = {}
    checkpoints = gw.compactions.valid(view.session.key, req.messages)
    for c in cands:
        window = c.entry.capabilities.context_window
        if window is None or with_margin(raw[c.model]) + reserve[c.model] <= window:
            continue
        counter = gw.tokens.counter(c.model)
        result = fit(
            req,
            count=counter.count_request,
            count_text=counter.count_text,
            window=window,
            reserve=reserve[c.model],
            keep_recent_turns=context.keep_recent_turns,
            pin_first_user=context.pin_first_user,
            checkpoints=checkpoints,
        )
        if result.fits:
            out[c.model] = result
    return out
