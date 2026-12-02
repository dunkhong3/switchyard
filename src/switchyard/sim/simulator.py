"""A deterministic discrete-event simulator that runs the real router and pacing controller (M13).

A heap holds every future event, which is an arrival, a first token, a
completion, a hedge check or a pacing step, and the loop jumps from one to
the next in virtual time, so a simulated day takes seconds. Each arrival is
decided by the real `Router.decide`, with a snapshot of the simulated local
backend, whose queue, batch and congestion price follow the latency
predictor of design section 10.5 and a fake profile, and the API model's
latency and price come from the catalog. The pacing controller of design
section 8.6 moves lambda every simulated minute from the spend so far.
A local backend has `max_num_seqs` slots, a request waits in a queue for
one, its first token comes after the fixed start and the prefill of its
prompt, and each output token takes the decode time of the batch it joined.
Results depend only on the scenario and its seed.
"""

from __future__ import annotations

import heapq
import math
import random
import statistics
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from switchyard.core.config import PaymentConfig, PolicyConfig
from switchyard.core.snapshot import BackendState, Snapshot
from switchyard.core.types import CanonicalRequest, Message, TextPart
from switchyard.cost.catalog import CatalogEntry, load_catalog
from switchyard.cost.estimate import api_cost, congestion_price, local_rates
from switchyard.governance.pacing import curve_share, hourly_curve, linear_share, pace
from switchyard.local.latency_model import LocalLatencyModel, from_fake_profile
from switchyard.providers.fake.profile import load_profile
from switchyard.routing.constraints import Backend, Candidate, Limits
from switchyard.routing.engine import DecisionInput, Router
from switchyard.routing.latency import DEFAULT_OUTPUT_TPS, PREFILL_TPS
from switchyard.routing.predictors.base import LabelStats
from switchyard.routing.predictors.prior import PriorPredictor
from switchyard.routing.tasks import TaskClassifier
from switchyard.sim.workload import SimRequest, WorkloadConfig, requests

LOCAL, API = "sim-local", "sim-api"
EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
SKILL_LABELS = 200


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "scenario"
    seed: int = 7
    duration_s: float = Field(default=3600.0, gt=0.0)
    workload: WorkloadConfig = Field(default_factory=WorkloadConfig)
    catalog: str = "catalog/models.yaml"
    profile: str = "tests/fixtures/fake_profiles/default.yaml"
    local_model: str = "fake/small"
    api_model: str = "fake/large"
    max_num_seqs: int | None = None
    payment: PaymentConfig = Field(
        default_factory=lambda: PaymentConfig(
            mode="owned", active_watts=300, idle_watts=50, usd_per_kwh=0.30
        )
    )
    policy: Literal["utility", "local_first"] = "utility"
    lambda_init: float = 40.0
    congestion_pi0: float = 0.0
    hedge_after_ms: float | None = None
    budget_usd: float | None = None
    pacing_interval_s: float = 60.0
    # 'learned' gives F(t) the hourly traffic of an earlier simulated day, as a ledger would.
    pacing_curve: Literal["linear", "learned"] = "linear"
    pacing_eta: float = Field(default=0.5, gt=0.0)
    interactive_ttft_ms: float = 1_000.0
    batch_e2e_ms: float = 30_000.0


class Loop:
    """Events in time order, with ties broken by the order they were scheduled."""

    def __init__(self) -> None:
        self.heap: list[tuple[float, int, Callable[[], None]]] = []
        self.now = 0.0
        self.seq = 0

    def at(self, t: float, fn: Callable[[], None]) -> None:
        heapq.heappush(self.heap, (t, self.seq, fn))
        self.seq += 1

    def run(self) -> None:
        while self.heap:
            t, _, fn = heapq.heappop(self.heap)
            self.now = t
            fn()


@dataclass
class Job:
    req: SimRequest
    on_first: Callable[[Job, float], None]
    on_done: Callable[[Job, float], None]
    api: bool = False
    first: float | None = None
    cancelled: bool = False


def _jitter(rng: random.Random, sigma: float) -> float:
    return math.exp(rng.gauss(-sigma * sigma / 2, sigma)) if sigma > 0 else 1.0


class LocalSim:
    def __init__(
        self, loop: Loop, model: LocalLatencyModel, rng: random.Random, horizon_s: float = math.inf
    ) -> None:
        self.loop = loop
        self.model = model
        self.rng = rng
        # Busy time counts only up to the end of the run, so utilization stays a share of it.
        self.horizon_s = horizon_s
        self.slots = model.max_num_seqs
        self.running = 0
        self.queue: deque[Job] = deque()
        self.busy_slot_s = 0.0

    @property
    def waiting(self) -> int:
        return len(self.queue)

    def submit(self, job: Job) -> None:
        if self.running < self.slots:
            self._start(job)
        else:
            self.queue.append(job)

    def cancel(self, job: Job) -> None:
        job.cancelled = True
        if job in self.queue:
            self.queue.remove(job)

    def _start(self, job: Job) -> None:
        others = self.running
        self.running += 1
        jitter = _jitter(self.rng, self.model.sigma)
        ttft = (
            (self.model.ttft_base_ms + job.req.input_tokens / self.model.prefill_tps * 1000.0)
            * jitter
            / 1000.0
        )
        decode = job.req.output_tokens * self.model.per_token_ms(others) * jitter / 1000.0
        start = self.loop.now
        self.loop.at(start + ttft, lambda: job.on_first(job, self.loop.now))
        self.loop.at(start + ttft + decode, lambda: self._finish(job, start))

    def _finish(self, job: Job, start: float) -> None:
        self.running -= 1
        self.busy_slot_s += max(
            0.0, min(self.loop.now, self.horizon_s) - min(start, self.horizon_s)
        )
        job.on_done(job, self.loop.now)
        while self.queue and self.running < self.slots:
            self._start(self.queue.popleft())


class ApiSim:
    """A hosted model with no queue, its latency drawn around the catalog's prior."""

    def __init__(
        self, loop: Loop, entry: CatalogEntry, rng: random.Random, sigma: float = 0.3
    ) -> None:
        self.loop = loop
        self.entry = entry
        self.rng = rng
        self.sigma = sigma

    def cost_usd(self, req: SimRequest) -> float:
        return (
            api_cost(
                self.entry, input_tokens=req.input_tokens, output_tokens=req.output_tokens
            ).total_nusd
            / 1e9
        )

    def submit(self, job: Job) -> None:
        prior = self.entry.latency_prior
        ttft_ms = (prior.ttft_ms_p50 or 800.0) * _jitter(self.rng, self.sigma)
        ttft = ttft_ms / 1000.0 + job.req.input_tokens / PREFILL_TPS
        out = (
            job.req.output_tokens
            / (prior.output_tps_p50 or DEFAULT_OUTPUT_TPS)
            * _jitter(self.rng, self.sigma)
        )
        start = self.loop.now
        self.loop.at(start + ttft, lambda: job.on_first(job, self.loop.now))
        self.loop.at(start + ttft + out, lambda: job.on_done(job, self.loop.now))


@dataclass
class Outcome:
    req: SimRequest
    served_by: str = ""
    first: float | None = None
    done: float | None = None
    cost_usd: float = 0.0
    hedged: bool = False

    @property
    def ttft_ms(self) -> float:
        return ((self.first or self.req.t) - self.req.t) * 1000.0

    @property
    def e2e_ms(self) -> float:
        return ((self.done or self.req.t) - self.req.t) * 1000.0


@dataclass
class Simulation:
    scenario: Scenario
    loop: Loop = field(default_factory=Loop)
    outcomes: list[Outcome] = field(default_factory=lambda: list[Outcome]())
    lam: float = 40.0
    spent_usd: float = 0.0
    pacing: list[tuple[float, float, float, float]] = field(
        default_factory=lambda: list[tuple[float, float, float, float]]()
    )
    decisions: int = 0
    decide_s: float = 0.0

    def __post_init__(self) -> None:
        s = self.scenario
        catalog = load_catalog(s.catalog)
        local_entry, api_entry = catalog.get(s.local_model), catalog.get(s.api_model)
        if local_entry is None or api_entry is None:
            raise ValueError(f"the catalog lacks {s.local_model} or {s.api_model}")
        profile = load_profile(s.profile)
        latency = from_fake_profile(profile.models[s.local_model])
        if s.max_num_seqs is not None:
            latency.max_num_seqs = s.max_num_seqs
            latency.queue_step_ms *= (
                profile.models[s.local_model].capacity.max_num_seqs / s.max_num_seqs
            )
        stats = LabelStats()
        for model in (s.local_model, s.api_model):
            skills = profile.models[model].skills
            for task in s.workload.tasks:
                rate = skills.get(task, skills.get("default", 0.5))
                hits = round(rate * SKILL_LABELS)
                for i in range(SKILL_LABELS):
                    stats.add(model=model, task=task, family=None, label=1.0 if i < hits else 0.0)
        self.router = Router(
            classifier=TaskClassifier(),
            predictor=PriorPredictor({s.local_model: local_entry, s.api_model: api_entry}, stats),
        )
        self.router.local_latency = {s.local_model: latency}
        self.candidates = (
            Candidate(s.local_model, local_entry, (Backend(LOCAL, True),)),
            Candidate(s.api_model, api_entry, (Backend(API, False),)),
        )
        self.policy = PolicyConfig(type="utility")
        self.lam = s.lambda_init
        self.curve: list[float] = []
        if s.pacing_curve == "learned":
            history = requests(s.workload, 86_400.0, s.seed + 1)
            self.curve = hourly_curve([EPOCH + timedelta(seconds=r.t) for r in history])
        rng = random.Random(s.seed)
        self.local = LocalSim(
            self.loop, latency, random.Random(rng.random()), horizon_s=s.duration_s
        )
        self.api = ApiSim(self.loop, api_entry, random.Random(rng.random()))
        self.templates = {
            kind: CanonicalRequest(
                request_id=f"sim-{kind}",
                received_at=EPOCH,
                app="default",
                key_id="sim",
                inbound="openai_chat",
                requested_model="switchyard/auto",
                messages=[Message(role="user", parts=[TextPart(text="simulated")])],
                stream=kind == "interactive",
            )
            for kind in ("interactive", "batch")
        }

    def _snapshot(self) -> Snapshot:
        local = self.local
        kv = min(1.0, local.running / local.slots)
        congestion = congestion_price(
            self.scenario.congestion_pi0,
            kv_usage=kv,
            running=local.running,
            waiting=local.waiting,
            max_num_seqs=local.slots,
        )
        gpu, wall = local_rates(self.scenario.payment, congestion)
        state = BackendState(
            running=local.running,
            waiting=local.waiting,
            kv_cache_usage=kv,
            gpu_usd_per_s=gpu,
            wall_usd_per_s=wall,
        )
        return Snapshot(
            taken_at="simulation",
            lambda_=self.lam,
            mu=self.policy.mu,
            backends={Snapshot.backend_key(LOCAL, self.scenario.local_model): state},
        )

    def _route(self, req: SimRequest) -> str:
        if self.scenario.policy == "local_first":
            return LOCAL
        s = self.scenario
        slo = s.interactive_ttft_ms if req.kind == "interactive" else s.batch_e2e_ms
        models = (s.local_model, s.api_model)
        inp = DecisionInput(
            req=self.templates[req.kind],
            candidates=self.candidates,
            raw_tokens=dict.fromkeys(models, req.input_tokens),
            exact_tokens=frozenset(models),
            limits=Limits(latency_slo_ms=int(slo), max_cost_usd=10.0),
            policy_name="sim",
            policy=self.policy,
            policies={"sim": self.policy},
            output_reserve=dict.fromkeys(models, 4_096),
            floor=0.0,
            task_hint=req.task,
        )
        t = time.perf_counter()
        decision = self.router.decide(inp, self._snapshot())
        self.decide_s += time.perf_counter() - t
        self.decisions += 1
        return LOCAL if decision.model == s.local_model else API

    def _arrive(self, req: SimRequest) -> None:
        outcome = Outcome(req)
        self.outcomes.append(outcome)
        target = self._route(req)
        outcome.served_by = target
        jobs: list[Job] = []

        def first(job: Job, t: float) -> None:
            job.first = t
            if outcome.first is None:
                outcome.first = t
                # The first answer to start streaming wins, and a hedge's loser gives up its place.
                for other in jobs:
                    if other is not job and not other.api:
                        self.local.cancel(other)

        def done(job: Job, t: float) -> None:
            if job.api:
                # An API call is paid for whether or not its hedge partner won.
                cost = self.api.cost_usd(req)
                outcome.cost_usd += cost
                self.spent_usd += cost
            if not job.cancelled and outcome.done is None:
                outcome.done = t

        primary = Job(req, first, done, api=target == API)
        jobs.append(primary)
        if primary.api:
            self.api.submit(primary)
            return
        self.local.submit(primary)
        after = self.scenario.hedge_after_ms
        if after is not None and req.kind == "interactive":

            def hedge() -> None:
                if primary.first is None and not primary.cancelled:
                    outcome.hedged = True
                    backup = Job(req, first, done, api=True)
                    jobs.append(backup)
                    self.api.submit(backup)

            self.loop.at(self.loop.now + after / 1000.0, hedge)

    def _pace(self) -> None:
        s = self.scenario
        if s.budget_usd is None:
            return
        now = EPOCH + timedelta(seconds=self.loop.now)
        end = EPOCH + timedelta(seconds=s.duration_s)
        share = (
            curve_share(now, EPOCH, end, self.curve)
            if self.curve
            else linear_share(now, EPOCH, end)
        )
        bounds = self.policy.lambda_
        self.lam = pace(
            self.lam,
            self.spent_usd,
            s.budget_usd,
            share,
            eta=s.pacing_eta,
            lam_min=bounds.min,
            lam_max=bounds.max,
        )
        self.pacing.append((self.loop.now, self.lam, self.spent_usd, s.budget_usd * share))

    def run(self) -> dict[str, Any]:
        s = self.scenario
        started = time.perf_counter()
        for req in requests(s.workload, s.duration_s, s.seed):
            self.loop.at(req.t, lambda r=req: self._arrive(r))
        if s.budget_usd is not None:
            steps = int(s.duration_s // s.pacing_interval_s)
            for k in range(1, steps + 1):
                self.loop.at(k * s.pacing_interval_s, self._pace)
        self.loop.run()
        return summarize(self, time.perf_counter() - started)


def _p(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))]


def summarize(sim: Simulation, wall_s: float) -> dict[str, Any]:
    s = sim.scenario
    inter = [o for o in sim.outcomes if o.req.kind == "interactive"]
    batch = [o for o in sim.outcomes if o.req.kind == "batch"]
    met = sum(1 for o in inter if o.ttft_ms <= s.interactive_ttft_ms) + sum(
        1 for o in batch if o.e2e_ms <= s.batch_e2e_ms
    )
    total = len(sim.outcomes)
    out: dict[str, Any] = {
        "scenario": s.name,
        "requests": total,
        "interactive_p95_ttft_ms": _p([o.ttft_ms for o in inter], 0.95),
        "batch_p95_e2e_ms": _p([o.e2e_ms for o in batch], 0.95),
        "met_targets_share": met / total if total else 0.0,
        "cost_usd": sim.spent_usd,
        "local_share": sum(1 for o in sim.outcomes if o.served_by == LOCAL) / total
        if total
        else 0.0,
        "hedged_share": sum(1 for o in inter if o.hedged) / len(inter) if inter else 0.0,
        "local_utilization": sim.local.busy_slot_s / (sim.local.slots * s.duration_s),
        "wall_s": wall_s,
        "decide_ms_mean": sim.decide_s * 1000.0 / sim.decisions if sim.decisions else None,
    }
    if s.budget_usd is not None and sim.pacing:
        tail = [lam for t, lam, _, _ in sim.pacing if t >= s.duration_s * 0.75]
        out["pacing"] = {
            "budget_usd": s.budget_usd,
            "spent_usd": sim.spent_usd,
            "relative_error": (sim.spent_usd - s.budget_usd) / s.budget_usd,
            "lambda_final": sim.lam,
            "lambda_tail_cv": statistics.pstdev(tail) / statistics.mean(tail)
            if len(tail) > 1
            else 0.0,
            "trajectory": [
                {"t": t, "lambda": lam, "spent": sp, "target": tg}
                for t, lam, sp, tg in sim.pacing[:: max(1, len(sim.pacing) // 96)]
            ],
        }
    return out


def load_scenario(path: Path) -> Scenario:
    import yaml

    return Scenario.model_validate(yaml.safe_load(path.read_text()))
