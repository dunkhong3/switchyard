"""The routing decision, a pure function from a request and a snapshot to a plan (design section 7.1).

`Router.decide` builds features, names the task, removes infeasible
candidates with a reason code each, predicts quality, cost and latency for
the rest, lets the policy rank them and writes a trace of all of it. It does
no I/O, so everything it reads is in its input, the snapshot or the router's
own artifacts, and the same input always gives the same trace hash.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from switchyard.context.sessions import Draw
from switchyard.core.config import PolicyConfig, ServingConfig, versioned
from switchyard.core.errors import NoFeasibleModel, QualityFloorUnmet
from switchyard.core.latency import LatencyEstimate
from switchyard.core.snapshot import Snapshot
from switchyard.core.types import CanonicalRequest
from switchyard.cost.catalog import CatalogEntry
from switchyard.cost.estimate import Throughput, estimate_api_cost_usd, gpu_seconds
from switchyard.cost.length_model import LengthModel
from switchyard.local.latency_model import LocalLatencyModel
from switchyard.routing import bandit, constraints, latency
from switchyard.routing.bandit import LinTS
from switchyard.routing.constraints import Candidate, Estimates, Limits
from switchyard.routing.embed import Vector
from switchyard.routing.escalation import Escalation
from switchyard.routing.features import Features, extract
from switchyard.routing.policies import simple
from switchyard.routing.policies.simple import Choice, FloorUnmet, Scored, Serving
from switchyard.routing.predictors.base import QualityEstimate, QualityPredictor
from switchyard.routing.predictors.prior import ROUNDING
from switchyard.routing.tasks import TaskClassifier
from switchyard.routing.trace import r6, trace_hash

MAX_FALLBACKS = 2
MAX_POLICY_DEPTH = 4


@dataclass(frozen=True)
class DecisionInput:
    req: CanonicalRequest
    candidates: tuple[Candidate, ...]
    raw_tokens: Mapping[str, int]
    exact_tokens: frozenset[str]
    limits: Limits
    policy_name: str
    policy: PolicyConfig
    policies: Mapping[str, PolicyConfig]
    output_reserve: Mapping[str, int]
    floor: float = 0.85
    floor_source: str = "app"
    floor_strict: bool = False
    # What proves that a model meets the floor and who serves a role until one has, where None
    # takes any model whose lower bound meets it, or else the highest predicted quality.
    serving: ServingConfig | None = None
    # The model whose predicted quality, less the margin, is the floor of this request, and the one
    # that its app names for the case that no model reaches the app's own floor.
    reference_model: str | None = None
    quality_margin: float = 0.02
    app_reference: str | None = None
    on_no_feasible: str = "error"
    task_hint: str | None = None
    # The role that the gateway knows the request by, or None when its prompt is all there is.
    role: str | None = None
    emb: Vector | None = None
    embedder: str = "none"
    predictor: str = "prior"
    # Session state, which makes a model whose cache holds the prefix cheaper
    # and keeps a session where it is unless moving gains enough (section 7.8).
    session_model: str | None = None
    session_family: str | None = None
    cached_prefix: Mapping[str, int] = field(default_factory=lambda: dict[str, int]())
    switch_margin: float = 0.01
    kappa_consistency: float = 0.0
    # Models whose request was fitted into their window, which costs quality (section 9.2).
    transformed: frozenset[str] = frozenset()
    transform_penalty: float = 0.05
    # Exploration (section 7.9), which the caller turns on only for an app that
    # opts in and never for a private app or a strict floor. A session draws once,
    # so `epsilon` is above zero only at its first request, and `draw` is what that
    # request drew. A model that failed the role `max_failures` times is not tried.
    draw: Draw | None = None
    epsilon: float = 0.0
    max_failures: float = 2.0
    # A session in trouble moves to its strong model, which then leads the plan (section 7.11).
    escalation: Escalation | None = None


DEFAULT_THRESHOLD = 0.8
# Policies that a cheaper model can win once it has proved itself, which are the only ones that
# try one (section 7.9).
EXPLORING_POLICIES = ("utility", "economy")
# How far from an app's floor a predicted quality may be and still start a role (section 7.6).
START_WITHIN = 0.05


@dataclass(frozen=True)
class CascadeStep:
    """One step of a cascade plan, with the verifiers that judge its answer and the score it must reach."""

    model: str
    verifiers: tuple[str, ...] = ()
    threshold: float = DEFAULT_THRESHOLD


@dataclass(frozen=True)
class Decision:
    model: str
    fallbacks: tuple[str, ...]
    backends: Mapping[str, tuple[constraints.Backend, ...]]
    trace: dict[str, Any]
    trace_hash: str
    snapshot_hash: str
    policy_label: str
    router_label: str
    features: Features
    degraded: str | None = None
    transforms: tuple[str, ...] = ()
    plan_type: str = "single"
    propensity: float = 1.0
    explored: bool = False
    # What the session's draw is after this request, for the session to keep.
    draw: Draw | None = None
    task_version: str = ""
    eliminated: Mapping[str, str] = field(default_factory=lambda: dict[str, str]())
    steps: tuple[CascadeStep, ...] = ()
    # The policy's own pick, which a trial passes over, or nothing when an escalation decided. Of
    # the feasible models, `proved` holds those that met the floor and `able` also those that were
    # likely to, which are none where the floor had to drop.
    pick: str = ""
    proved: frozenset[str] = frozenset()
    able: frozenset[str] = frozenset()


def expected_cascade_cost(costs: Sequence[float], escalation: Sequence[float]) -> float:
    """E[c] = c1 + p1 (c2 + p2 (c3 + ...)), where p_k is the chance step k escalates (design section 7.7)."""
    if not costs:
        return 0.0
    total = 0.0
    for cost, p in zip(
        reversed(costs), reversed([*escalation[: len(costs) - 1], 0.0]), strict=True
    ):
        total = cost + p * total
    return total


def policy_version(policy: PolicyConfig) -> str:
    payload = json.dumps(versioned(policy.model_dump(by_alias=True, mode="json")), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:7]


def expected_output(entry: CatalogEntry, task: str, max_output_tokens: int | None) -> int:
    out = entry.output_tokens_for(task)
    return min(out, max_output_tokens) if max_output_tokens is not None else out


def decision_cost(
    entry: CatalogEntry, local: bool, input_tokens: int, output_tokens: int, cached: int = 0
) -> float:
    """The marginal cash cost of an API call, which is zero for a local model, whose price the
    router works out from its backend's state in `Router._local_cost` (design section 8.4)."""
    if local or not entry.price.priced:
        return 0.0
    return estimate_api_cost_usd(
        entry,
        input_tokens=input_tokens,
        expected_cached=cached,
        planned_writes={},
        expected_output=output_tokens,
    )


@dataclass
class Router:
    classifier: TaskClassifier
    predictor: QualityPredictor
    # Predictors by the spec a policy names, such as 'live' or 'knn@v2', with
    # `predictor` serving every spec that is missing here.
    predictors: dict[str, QualityPredictor] = field(
        default_factory=lambda: dict[str, QualityPredictor]()
    )
    lengths: LengthModel | None = None
    local_latency: dict[str, LocalLatencyModel] = field(
        default_factory=lambda: dict[str, LocalLatencyModel]()
    )
    # How many of the models worth trying a session's draw may go to, the likeliest first, which is
    # one, and which only a replay raises, to compare (section 7.9).
    pool_size: int = 1
    # Where bandit posteriors live, one folder for each policy, loaded when first named.
    bandit_root: Path | None = None
    bandits: dict[tuple[str, str], LinTS | None] = field(
        default_factory=lambda: dict[tuple[str, str], LinTS | None]()
    )

    def predictor_for(self, spec: str) -> QualityPredictor:
        return self.predictors.get(spec, self.predictor)

    def bandit_for(self, policy: str, posterior: str) -> LinTS | None:
        key = (policy, posterior)
        if key not in self.bandits:
            root = self.bandit_root
            self.bandits[key] = bandit.load(root / policy, posterior) if root else None
        return self.bandits[key]

    def output_tokens(self, model: str, entry: CatalogEntry, task: str, limit: int | None) -> int:
        """The expected output length, from the length model where it has data and the catalog otherwise."""
        found = self.lengths.predict(model, task, limit) if self.lengths is not None else None
        return found[0] if found is not None else expected_output(entry, task, limit)

    def _tokens(self, inp: DecisionInput, snapshot: Snapshot) -> dict[str, int]:
        out: dict[str, int] = {}
        for model, raw in inp.raw_tokens.items():
            ratio = 1.0 if model in inp.exact_tokens else snapshot.token_ratios.get(model, 1.0)
            out[model] = math.ceil(raw * ratio)
        return out

    def _estimates(
        self, inp: DecisionInput, snapshot: Snapshot, features: Features
    ) -> dict[str, tuple[Estimates, latency.LatencyEstimate]]:
        out: dict[str, tuple[Estimates, latency.LatencyEstimate]] = {}
        for c in inp.candidates:
            tokens = features.input_tokens.get(c.model, 0)
            output = self.output_tokens(c.model, c.entry, features.task, features.max_output_tokens)
            pairs = [self._latency(inp, c, b, snapshot, tokens, output) for b in c.backends]
            lat = min((pair[0] for pair in pairs), key=lambda e: e.p50_ms)
            awake = min(pair[1].p50_ms for pair in pairs)
            cached = inp.cached_prefix.get(c.model, 0)
            cost = (
                min(
                    self._local_cost(c, b, snapshot, tokens - cached, output, pair[0])
                    for b, pair in zip(c.backends, pairs, strict=True)
                )
                if c.local
                else decision_cost(c.entry, c.local, tokens, output, cached)
            )
            reserve = inp.output_reserve.get(c.model, 0)
            out[c.model] = (Estimates(cost, lat.p50_ms, reserve, awake), lat)
        return out

    def _local_cost(
        self,
        c: Candidate,
        b: constraints.Backend,
        snapshot: Snapshot,
        uncached: int,
        output: int,
        lat: LatencyEstimate,
    ) -> float:
        """g x the backend's price per GPU-second, plus wall-clock time for a serverless one, where g
        is the prefill of the uncached prompt plus this request's share of a batched decode."""
        state = snapshot.backend(b.provider_id, c.model)
        if state.gpu_usd_per_s <= 0 and state.wall_usd_per_s <= 0:
            return 0.0
        model = self.local_latency.get(c.model)
        if model is not None:
            batch = max(1, min(state.running + 1, model.max_num_seqs))
            throughput = Throughput(
                model.prefill_tps, batch * 1000.0 / model.per_token_ms(state.running)
            )
        else:
            tps = c.entry.latency_prior.output_tps_p50 or latency.DEFAULT_OUTPUT_TPS
            throughput = Throughput(latency.PREFILL_TPS, tps * max(1, state.running + 1))
        g = gpu_seconds(max(0, uncached), output, throughput)
        return g * state.gpu_usd_per_s + lat.total_p50_ms / 1000.0 * state.wall_usd_per_s

    def _latency(
        self,
        inp: DecisionInput,
        c: Candidate,
        b: constraints.Backend,
        snapshot: Snapshot,
        tokens: int,
        output: int,
    ) -> tuple[LatencyEstimate, LatencyEstimate]:
        """A backend's latency as it stands and as it would be awake, from its fitted model when it is
        local and has one, so its queue counts, and otherwise from its last answers in the ledger,
        which the snapshot carries for a hosted model, or from the catalog prior.

        The awake estimate is what the `asleep_too_slow` constraint adds the wake
        time to, so the wake is counted once, whichever backend is fastest.
        """
        state = snapshot.backend(b.provider_id, c.model)
        slo = inp.limits.latency_slo_ms
        local = self.local_latency.get(c.model) if b.local else None
        if local is not None:
            awake = local.estimate(
                prompt_tokens=tokens,
                output_tokens=output,
                running=state.running,
                waiting=state.waiting,
                streaming=inp.req.stream,
                slo_ms=slo,
            )
            if state.asleep:
                # A sleeping model first wakes, which design section 10.5 adds to its TTFT.
                return awake.delayed(state.wake_s * 1000.0, slo, local.sigma), awake
            return awake, awake
        kw: dict[str, Any] = {
            "input_tokens": tokens,
            "output_tokens": output,
            "streaming": inp.req.stream,
            "slo_ms": slo,
            "local": b.local,
        }
        now = latency.predict(c.entry, backend=state, **kw)
        if not state.asleep:
            return now, now
        return now, latency.predict(c.entry, backend=replace(state, asleep=False), **kw)

    def _feasible(
        self,
        inp: DecisionInput,
        snapshot: Snapshot,
        features: Features,
        estimates: dict[str, Estimates],
    ) -> tuple[constraints.Outcome, list[str]]:
        args = (inp.candidates, inp.req, features, inp.limits, snapshot, estimates)
        outcome = constraints.apply(*args)
        if outcome.feasible or inp.on_no_feasible == "error":
            return outcome, []
        if inp.on_no_feasible == "relax_cost_cap":
            return constraints.apply(*args, skip=frozenset({"over_cost_cap"})), ["relaxed_cost_cap"]
        return constraints.apply(*args, skip=constraints.LATENCY_CODES), ["relaxed_latency"]

    def _rank(
        self,
        name: str,
        policy: PolicyConfig,
        inp: DecisionInput,
        scored: list[Scored],
        features: Features,
        serving: Serving,
        depth: int = 0,
    ) -> Choice:
        if depth > MAX_POLICY_DEPTH:
            raise NoFeasibleModel(f"policy {name} delegates too deeply")
        kind = policy.type
        if kind == "fixed":
            return simple.fixed(policy, scored)
        if kind == "economy":
            return simple.economy(scored, serving)
        if kind == "ladder":
            return simple.ladder(scored, policy.thresholds, serving.floor)
        if kind == "quality":
            return simple.quality(scored)
        if kind == "cascade":
            # The single decision a cascade makes before any call, which a stream
            # that skips the cascade uses, is utility over the cascade's models.
            in_cascade = {step.model for step in policy.steps}
            steps = [x for x in scored if x.model in in_cascade]
            choice = simple.utility(steps, replace(serving, strict=False))
            choice.reasons.insert(0, "cascade")
            return choice
        if kind == "bandit" and policy.base is not None and policy.base in inp.policies:
            # Until the bandit explores in M15, it ranks exactly like its base policy.
            base = inp.policies[policy.base]
            return self._rank(policy.base, base, inp, scored, features, serving, depth + 1)
        if kind == "rules":
            rule = simple.first_rule(policy.rules, features)
            target = (rule.policy or rule.model) if rule else policy.default
            if target is not None and target in inp.policies:
                delegate = inp.policies[target]
                choice = self._rank(target, delegate, inp, scored, features, serving, depth + 1)
                choice.reasons.insert(0, f"rule:{target}")
                return choice
            feasible = {s.model for s in scored}
            if target is not None and target in feasible:
                rest = [s.model for s in sorted(scored, key=simple.by_utility) if s.model != target]
                return Choice([target, *rest], [f"rule:{target}"])
        return simple.utility(scored, serving)

    @staticmethod
    def _serving(inp: DecisionInput, floor: float, source: str) -> Serving:
        """What a model must show here, from the config's rule and the floor (section 7.6).

        A strict floor keeps its own promise, which is that a model whose lower
        bound is under it never serves, and beside a reference model the floor
        already says how close to that model a predicted quality has to be.
        """
        rule = inp.serving
        if rule is None or inp.floor_strict:
            return Serving(floor, strict=inp.floor_strict)
        start = rule.start
        if start is not None:
            low, high = floor - START_WITHIN, floor + START_WITHIN
            start = floor if source == "reference" else min(max(start, low), high)
        return Serving(floor, own=rule.proof == "own", start=start, below=rule.below_reference)

    def _reference(
        self, inp: DecisionInput, outcome: constraints.Outcome, features: Features, serving: Serving
    ) -> Candidate | None:
        """The model that the app settles for where none reaches its floor, or None when the rule
        has no use for one, as beside a request's own reference model (section 7.6).

        It is the one that the app names, or else the cheapest that the
        catalog's guess alone calls likely, of the models that this request may
        go to at all. A hosted one goes before a local one, whose price is next
        to nothing, because beside a local one the router would never pay for a
        role that it fails. The price leaves the prompt cache out, so that a
        session keeps its reference model while its cache fills.
        """
        if serving.below is None or serving.start is None or inp.reference_model is not None:
            return None
        able = [
            c
            for c in inp.candidates
            if outcome.eliminated.get(c.model, "unhealthy") in constraints.PASSING_CODES
        ]
        named = next((c for c in able if c.model == inp.app_reference), None)
        if named is not None:
            return named
        likely = [c for c in able if c.entry.quality_for(features.task) >= serving.start]

        def price(c: Candidate) -> tuple[float, str]:
            tokens = features.input_tokens.get(c.model, 0)
            output = self.output_tokens(c.model, c.entry, features.task, features.max_output_tokens)
            return decision_cost(c.entry, c.local, tokens, output), c.model

        return min([c for c in likely if not c.local] or likely, key=price, default=None)

    def _bandit(
        self,
        inp: DecisionInput,
        scored: Sequence[Scored],
        ranking: Sequence[str],
        features: Features,
        rng: random.Random | None,
    ) -> dict[str, Any] | None:
        """Thompson-sample among the base policy's ranking when the policy has a posterior.

        Each model's offset is its utility under the base policy, so the
        posterior only learns what the offline predictor gets wrong (section 7.9).
        """
        policy = inp.policy
        if policy.type != "bandit" or policy.posterior is None or rng is None or not ranking:
            return None
        model = self.bandit_for(inp.policy_name, policy.posterior)
        if model is None:
            return None
        utility = {x.model: x.utility for x in scored}
        x = model.features(
            features.task,
            max(features.input_tokens.values(), default=0),
            features.max_output_tokens or 0,
            inp.emb,
        )
        found = model.choose(list(ranking), {m: utility[m] for m in ranking}, x, rng)
        return {
            "bandit": f"lin_ts@{model.version}",
            "epsilon": 0.0,
            "propensity": found["propensity"],
            "explored": found["explored"],
            "greedy": found["greedy"],
            "shares": found["shares"],
            "chosen": found["chosen"],
        }

    def _pool(
        self, inp: DecisionInput, scored: Sequence[Scored], greedy: str, serving: Serving
    ) -> list[str]:
        """The model that a session may try, or none.

        One is worth trying when it would cost less than the policy's own pick,
        does not meet the floor yet and has not failed the role too often. Of
        those it is the one with the highest predicted quality, because that one
        is the most likely to earn the role (section 7.9).
        """
        price = {x.model: x.price_usd for x in scored}
        worth = [
            x
            for x in scored
            if x.price_usd < price[greedy]
            and not serving.met_by(x)
            and x.failures + ROUNDING < inp.max_failures
        ]
        return [x.model for x in sorted(worth, key=simple.by_quality)[: self.pool_size]]

    def _draw(
        self,
        inp: DecisionInput,
        scored: Sequence[Scored],
        greedy: str,
        serving: Serving,
        rng: random.Random | None,
    ) -> Draw | None:
        """What a session's first request draws, which with chance epsilon is a model to try, or
        None when it may not try one or none is worth trying."""
        if inp.epsilon <= 0.0 or inp.policy.type not in EXPLORING_POLICIES or rng is None:
            return None
        pool = self._pool(inp, scored, greedy, serving)
        if not pool:
            return None
        tried = pool[rng.randrange(len(pool))] if rng.random() < inp.epsilon else None
        return Draw(inp.epsilon, tuple(pool), tried)

    def _explore(
        self,
        inp: DecisionInput,
        held: Draw | None,
        scored: Sequence[Scored],
        greedy: str,
        serving: Serving,
        rng: random.Random | None,
    ) -> dict[str, Any]:
        """The model that the session's draw leads to, which is the policy's own pick unless the
        session went to a model from the pool, with the exact chance of that (section 7.9)."""
        draw = held or self._draw(inp, scored, greedy, serving, rng)
        if draw is None:
            return {"epsilon": 0.0, "propensity": 1.0, "explored": False, "chosen": greedy}
        chosen = draw.model or greedy
        return {
            "epsilon": draw.epsilon,
            "propensity": draw.chance(chosen, greedy),
            "explored": chosen != greedy,
            "held": held is not None,
            "greedy": greedy,
            "pool": list(draw.pool),
            "chosen": chosen,
            "draw": draw,
        }

    def decide(
        self, inp: DecisionInput, snapshot: Snapshot, rng: random.Random | None = None
    ) -> Decision:
        """Choose a plan, or raise `NoFeasibleModel` or `QualityFloorUnmet`, both of which answer 422.

        `rng` is the request's own generator, seeded from its ID, which exploration
        draws from, so a replay explores exactly as the original did.
        """
        started = time.perf_counter()
        started_cpu = time.thread_time()
        req = inp.req
        features = extract(
            req,
            input_tokens=self._tokens(inp, snapshot),
            sensitivity=inp.limits.sensitivity,
            emb=inp.emb,
            role=inp.role,
        )
        task, confidence, source = self.classifier.classify(features, inp.task_hint)
        features = replace(
            features,
            task=task,
            task_conf=confidence,
            task_source=source,
            session_model=inp.session_model,
            cached_prefix=dict(inp.cached_prefix),
        )
        both = self._estimates(inp, snapshot, features)
        estimates = {m: e for m, (e, _) in both.items()}
        outcome, relaxed = self._feasible(inp, snapshot, features, estimates)
        models = [c.model for c in inp.candidates]
        if inp.reference_model and inp.reference_model not in models:
            models.append(inp.reference_model)
        predictor = self.predictor_for(inp.predictor)
        predictions = predictor.predict(features, models)
        floor, floor_source = inp.floor, inp.floor_source
        if inp.reference_model is not None and inp.reference_model in predictions:
            floor = predictions[inp.reference_model].mean - inp.quality_margin
            floor_source = "reference"
        lam, mu = snapshot.lambda_, snapshot.mu

        def score(c: Candidate) -> Scored:
            q: QualityEstimate = predictions[c.model]
            if c.model in inp.transformed:
                q = q._replace(mean=max(0.0, q.mean - inp.transform_penalty))
            switch = (
                inp.kappa_consistency
                if inp.session_family is not None and c.entry.provider_family != inp.session_family
                else 0.0
            )
            est, lat = both[c.model]
            return Scored(
                model=c.model,
                q=q.mean,
                q_std=q.std,
                q_lcb=q.lcb(inp.policy.z),
                support=q.support,
                cost_usd=est.cost_usd,
                latency_p90_ms=lat.p90_ms,
                overshoot=lat.overshoot,
                utility=q.mean - lam * est.cost_usd - mu * lat.overshoot - switch,
                own=q.own,
                failures=q.failures,
                late_usd=mu * lat.overshoot / lam if lam > 0 else 0.0,
            )

        scored = [score(c) for c in outcome.feasible]
        serving = self._serving(inp, floor, floor_source)
        reference = self._reference(inp, outcome, features, serving)
        if reference is not None:
            serving = serving.beside(score(reference), scored)
        trace: dict[str, Any] = {
            "request_id": req.request_id,
            "policy": {
                "name": inp.policy_name,
                "type": inp.policy.type,
                "version": policy_version(inp.policy),
            },
            "router": {
                "predictor": predictor.name,
                "version": predictor.version,
                "task_classifier": self.classifier.version,
                "embedder": inp.embedder,
            },
            "snapshot": {
                "lambda": lam,
                "mu": mu,
                "budget_remaining_usd": snapshot.budget_remaining_usd,
                "backends": {
                    snapshot.backend_key(b.provider_id, c.model): snapshot.backend(
                        b.provider_id, c.model
                    ).as_dict()
                    for c in inp.candidates
                    for b in c.backends
                },
            },
            "features": features.to_trace(),
            "floor": {
                "value": r6(floor),
                "source": floor_source,
                "reference_model": reference.model if reference else inp.reference_model,
            },
        }
        if reference is not None and serving.reference is None:
            trace["floor"]["ruled_out"] = True
        if serving.lowered and serving.start is not None:
            trace["floor"]["lowered_to"] = r6(serving.start)
        if not scored:
            trace["candidates"] = self._candidates(inp, outcome, [], estimates, serving, None)
            raise NoFeasibleModel(
                "no model can serve this request: "
                + ", ".join(f"{m} ({r})" for m, r in sorted(outcome.eliminated.items())),
                eliminated=dict(outcome.eliminated),
                trace=trace,
            )
        escalation = self._escalation(inp, outcome, scored)
        if escalation is not None:
            trace["escalation"] = escalation
        if escalation is not None and escalation["applied"]:
            # The strong model leads, and the rest follow by quality as fallbacks, with no
            # stickiness, exploration or cascade, because the session is in trouble.
            target = str(escalation["target"])
            others = [x.model for x in sorted(scored, key=simple.by_quality) if x.model != target]
            choice, greedy = Choice([target, *others], ["escalated"]), ""
            exploration: dict[str, Any] = {
                "epsilon": 0.0,
                "propensity": 1.0,
                "explored": False,
                "chosen": target,
            }
        else:
            try:
                choice = self._rank(inp.policy_name, inp.policy, inp, scored, features, serving)
            except FloorUnmet as exc:
                raise QualityFloorUnmet(str(exc)) from None
            if not choice.ranking:
                raise NoFeasibleModel(f"policy {inp.policy_name} has no feasible model to choose")
            explores = inp.policy.type in EXPLORING_POLICIES
            held = inp.draw.among({x.model for x in scored}) if inp.draw and explores else None
            if held is None or held.model is None:
                # A session that tries a model is not bound to it by the policy, whose own pick
                # says what the session would get without the trial.
                choice = self._sticky(choice, scored, inp)
            greedy = choice.ranking[0]
            exploration = self._bandit(inp, scored, choice.ranking, features, rng) or self._explore(
                inp, held, scored, greedy, serving, rng
            )
        draw: Draw | None = exploration.pop("draw", None)
        chosen = exploration["chosen"]
        rest = [m for m in choice.ranking if m != chosen]
        fallbacks = tuple(rest[:MAX_FALLBACKS])
        feasible_models = {x.model for x in scored}
        steps = tuple(
            CascadeStep(
                step.model,
                tuple(step.verifiers),
                step.threshold if step.threshold is not None else DEFAULT_THRESHOLD,
            )
            for step in (inp.policy.steps if inp.policy.type == "cascade" else [])
            if step.model in feasible_models
        )
        if len(steps) < 2 or (escalation is not None and escalation["applied"]):
            steps = ()
        degraded = relaxed[0] if relaxed else choice.degraded
        transforms = tuple(outcome.transforms.get(chosen, []))
        trace["candidates"] = self._candidates(inp, outcome, scored, estimates, serving, chosen)
        trace["plan"] = (
            {
                "type": "cascade",
                "model": chosen,
                "fallbacks": list(fallbacks),
                "steps": [
                    {"model": st.model, "verifiers": list(st.verifiers), "threshold": st.threshold}
                    for st in steps
                ],
                # Until escalation rates are measured per task and family, a step's
                # chance to escalate is one minus its predicted quality.
                "expected_cost_usd": r6(
                    expected_cascade_cost(
                        [estimates[st.model].cost_usd for st in steps],
                        [1.0 - predictions[st.model].mean for st in steps],
                    )
                ),
            }
            if steps
            else {"type": "single", "model": chosen, "fallbacks": list(fallbacks)}
        )
        trace["exploration"] = {
            k: r6(v) if k == "propensity" else v for k, v in exploration.items() if k != "chosen"
        }
        trace["transforms"] = list(transforms)
        trace["reasons"] = [*relaxed, *choice.reasons]
        trace["counterfactual"] = self._counterfactual(inp, features, estimates)
        digest = trace_hash(trace)
        trace["decided_in_us"] = round((time.perf_counter() - started) * 1e6)
        # The thread's own CPU time, which a starved machine or another thread holding the GIL,
        # which is Python's global lock, does not stretch as it stretches the wall clock.
        trace["decided_cpu_us"] = round((time.thread_time() - started_cpu) * 1e6)
        feasible = {c.model: c.backends for c in outcome.feasible}
        proved = frozenset(x.model for x in scored if serving.met_by(x))
        likely = (x.model for x in scored if serving.likely(x) and not serving.lowered)
        return Decision(
            model=chosen,
            fallbacks=fallbacks,
            backends=feasible,
            trace=trace,
            trace_hash=digest,
            snapshot_hash=snapshot.digest(),
            policy_label=f"{inp.policy_name}@{trace['policy']['version']}",
            router_label=f"{predictor.name}@{predictor.version}",
            features=features,
            degraded=degraded,
            transforms=transforms,
            task_version=self.classifier.version,
            eliminated=dict(outcome.eliminated),
            steps=steps,
            plan_type="cascade" if steps else "single",
            propensity=float(exploration["propensity"]),
            explored=bool(exploration["explored"]),
            draw=draw,
            pick=greedy,
            proved=proved,
            able=proved.union(likely),
        )

    @staticmethod
    def _escalation(
        inp: DecisionInput, outcome: constraints.Outcome, scored: list[Scored]
    ) -> dict[str, Any] | None:
        """Where a session in trouble moves, which is the app's strong model or, when it names
        none, the feasible candidate with the highest predicted quality, and whether it can."""
        esc = inp.escalation
        if esc is None:
            return None
        target = esc.model or (min(scored, key=simple.by_quality).model if scored else None)
        found = {x.model for x in scored}
        out: dict[str, Any] = {**esc.as_trace(), "target": target, "applied": target in found}
        if target not in found:
            out["blocked"] = (
                outcome.eliminated.get(target, "not_a_candidate") if target else "no_candidate"
            )
        return out

    @staticmethod
    def _sticky(choice: Choice, scored: list[Scored], inp: DecisionInput) -> Choice:
        """Keep the session's model unless the policy's pick beats it by more than the switch margin."""
        current = inp.session_model
        by_model = {x.model: x for x in scored}
        if current is None or current not in by_model or choice.ranking[0] == current:
            return choice
        if by_model[choice.ranking[0]].utility - by_model[current].utility > inp.switch_margin:
            return choice
        ranking = [current, *(m for m in choice.ranking if m != current)]
        return Choice(ranking, [*choice.reasons, "session_sticky"], choice.degraded)

    @staticmethod
    def _candidates(
        inp: DecisionInput,
        outcome: constraints.Outcome,
        scored: list[Scored],
        estimates: Mapping[str, Estimates],
        serving: Serving,
        chosen: str | None,
    ) -> list[dict[str, Any]]:
        rows: dict[str, dict[str, Any]] = {}
        for s in scored:
            rows[s.model] = {
                "model": s.model,
                "q": r6(s.q),
                "q_std": r6(s.q_std),
                "q_lcb": r6(s.q_lcb),
                "support": r6(s.support),
                "cost_usd": r6(s.cost_usd),
                "latency_p90_ms": round(s.latency_p90_ms, 1),
                "overshoot": r6(s.overshoot),
                "utility": r6(s.utility),
            }
            if serving.met_by(s):
                rows[s.model]["meets_floor"] = True
            if s.model == chosen:
                rows[s.model]["chosen"] = True
        for model, reason in outcome.eliminated.items():
            rows[model] = {
                "model": model,
                "eliminated": reason,
                "cost_usd": r6(estimates[model].cost_usd),
            }
        order = [c.model for c in inp.candidates]
        return [rows[m] for m in order if m in rows]

    @staticmethod
    def _counterfactual(
        inp: DecisionInput, features: Features, estimates: Mapping[str, Estimates]
    ) -> dict[str, dict[str, Any]]:
        """What the reference model and the frontier model, the one the catalog rates highest for this task, would cost."""
        out: dict[str, dict[str, Any]] = {}
        if inp.reference_model and inp.reference_model in estimates:
            out["reference"] = {
                "model": inp.reference_model,
                "cost_usd": r6(estimates[inp.reference_model].cost_usd),
            }
        priced = [c for c in inp.candidates if not c.local]
        if priced:
            frontier = max(
                priced,
                key=lambda c: (c.entry.quality_for(features.task), estimates[c.model].cost_usd),
            )
            out["frontier"] = {
                "model": frontier.model,
                "cost_usd": r6(estimates[frontier.model].cost_usd),
            }
        return out
