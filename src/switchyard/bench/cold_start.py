"""What a new install learns from its own traffic, by the rule that serves and tries its models (M35).

A gateway that starts with an empty ledger knows no more of a model than the
catalog's guess, so which model it serves and which it tries decide what it
ever learns. This plays that start many times with the real router. Each
session goes whole to the model that the router chooses, ends well as often
as that model solved such tasks when it played AgentLoop alone in the
published runs, costs what a task cost it there, and is reported to the
router at once, as an app would through `/v1/feedback`.

The sessions are a mix of six roles, which are the prompt families of the
tasks they come from, five of them easy and one hard. Every rule sees the
same sessions in the same order, with the same luck, which is one random
number a session that says how good a model has to be to solve it, so two
rules differ only by what they choose. It reads published results and calls
no model, and it is seeded, so `make reproduce` gets the same numbers again.
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from switchyard.agentloop.runner import MAX_OUTPUT_TOKENS
from switchyard.agentloop.tasks import Task
from switchyard.bench.labels import STEP_TASK, request_of
from switchyard.bench.publish import write_report
from switchyard.bench.runs import Run, environment
from switchyard.core.config import PriorConfig, ServingConfig
from switchyard.core.rng import request_rng
from switchyard.core.snapshot import Snapshot
from switchyard.core.types import CanonicalRequest
from switchyard.cost.catalog import Catalog, CatalogEntry
from switchyard.routing.constraints import Backend, Candidate, Limits
from switchyard.routing.engine import DecisionInput, Router, decision_cost
from switchyard.routing.features import prompt_family
from switchyard.routing.predictors.prior import ruled_prior
from switchyard.routing.tasks import TaskClassifier
from switchyard.routing.virtual import BUILTIN_POLICIES

# AgentLoop's level of its variants, whose five kinds are five easy roles, and of its hard tier.
EASY, HARD = "5", "6"
# The runs of E7 in which single models played alone, and the runs of AgentLoop itself. They are
# named one by one because a later result would change a published replay, and because a run that
# holds the same calls as another, such as `e7-m28`, would count them twice.
RUNS = ("e7", "e7-m32", "e7-m32-haiku", "e7-m32-variants", "e7-m33")
PLAYED = (
    "anthropic-claude-haiku-5-5-variants-20261208T063108Z",
    "anthropic-claude-haiku-5-5-hard-20261211T103822Z",
    "anthropic-claude-sonnet-5-5-variants-20261208T063802Z",
    "anthropic-claude-sonnet-5-5-hard-20261211T110025Z",
    "openai-gpt-6-luna-variants-20261209T175848Z",
    "openai-gpt-6-luna-hard-20261211T105304Z",
    "openai-gpt-6.1-terra-variants-20261209T181216Z",
)
# Two arms of E7 that one model played under a name of their own.
ALONE = {
    "always_cheap": "anthropic/claude-haiku-5-5",
    "always_frontier": "anthropic/claude-fable-5-2",
}
# A model that nobody played on the easy tasks is taken to solve them all, at the price of its hard
# ones times what an easy one cost this model beside a hard one.
LIKE = "anthropic/claude-sonnet-5-5"
# The best single model, which every rule is compared with, and what beating it means, which is the
# rule of the live test that follows (ADR 0049).
SINGLE = "openai/gpt-6.1-terra"
SAVING = 0.20
FEWER = 10
# How the sessions are split, which are as many as the live test has and as many again.
FIRST = 300
BLOCK = 50
DRAWS = 200
LOW_TAIL = 0.05
# Quality per dollar, as the example config starts it, which only 'balanced' uses.
LAMBDA = 40.0

OWN = ServingConfig(proof="own", start=0.80)
GUESS = ServingConfig(proof="any", start=0.80)
RELEASED = ServingConfig(proof="any", start=None)


@dataclass(frozen=True)
class Rule:
    """Which model serves a role and which it tries, as the config of one app would say it."""

    says: str
    policy: str = "economy"
    floor: float = 0.85
    serving: ServingConfig = field(default_factory=lambda: OWN)
    epsilon: float = 0.0
    max_failures: float = 2.0
    # Two variants that no config offers, which are a trial of any model that is worth one, with
    # the same chance, and the limit on failures for the model that serves as well.
    any_trial: bool = False
    ends_serving: bool = False


RULES: Mapping[str, Rule] = {
    "released": Rule("the rule of `v1.1.0`, without trials", "balanced", serving=RELEASED),
    "serve": Rule("own labels, without trials"),
    "serve_try": Rule("own labels, with trials", epsilon=0.10),
    "by_utility": Rule("own labels, with trials", "balanced", epsilon=0.10),
    "any_trial": Rule("trials of any cheaper model", epsilon=0.10, any_trial=True),
    "ends_serving": Rule("two failures end serving as well", epsilon=0.10, ends_serving=True),
    "serve_try_75": Rule("own labels, with trials", floor=0.75, epsilon=0.10),
    "guess_counts": Rule("the guess counts, with trials", floor=0.75, serving=GUESS, epsilon=0.10),
}


@dataclass(frozen=True)
class Record:
    """What a model did alone on the tasks of one level, over all the runs that played it."""

    solved: int = 0
    tasks: int = 0
    cost_usd: float = 0.0
    steps: float = 0.0
    # Whether nobody played it on these tasks, so that its record is worked out from another's.
    assumed: bool = False

    def plus(self, solved: int, tasks: int, cost_usd: float, steps: float) -> Record:
        return Record(
            self.solved + solved, self.tasks + tasks, self.cost_usd + cost_usd, self.steps + steps
        )

    @property
    def rate(self) -> float:
        return self.solved / self.tasks

    @property
    def session_usd(self) -> float:
        return self.cost_usd / self.tasks

    @property
    def step_usd(self) -> float:
        return self.cost_usd / self.steps


Records = dict[str, dict[str, Record]]


def read_records(root: Path) -> Records:
    """Each model's record by level, from the published runs in which it played alone."""
    found: Records = {}

    def add(model: str, level: str, *done: Any) -> None:
        levels = found.setdefault(model, {})
        levels[level] = levels.get(level, Record()).plus(*done)

    for run in RUNS:
        summary: dict[str, Any] = json.loads((root / run / "summary.json").read_text())
        for arm in summary["metrics"]["arms"]:
            model = str(ALONE.get(arm["arm"], arm["arm"]))
            if "/" not in model:
                continue  # A router played this one.
            for level, part in arm["by_level"].items():
                # An older summary gives cost and steps for the whole arm, which had one level.
                whole = len(arm["by_level"]) == 1
                cost = arm["cost_usd"] if whole else part["cost_usd"]
                steps = (
                    arm["steps"]["mean"] * arm["tasks"]
                    if whole
                    else sum(part["steps_by_model"].values())
                )
                add(model, level, part["passed"], part["tasks"], cost, steps)
    for name in PLAYED:
        played: dict[str, Any] = json.loads((root / "agentloop" / f"{name}.json").read_text())
        for row in played["results"]:
            done = (int(row["passed"]), 1, row["cost_usd"], row["steps"])
            add(played["model"], str(row["level"]), *done)
    like = found[LIKE]
    for levels in found.values():
        if HARD in levels and EASY not in levels:
            hard = levels[HARD]
            cost = hard.session_usd * like[EASY].session_usd / like[HARD].session_usd
            steps = hard.steps / hard.tasks * (like[EASY].steps / like[EASY].tasks)
            steps /= like[HARD].steps / like[HARD].tasks
            levels[EASY] = Record(1, 1, cost, steps, assumed=True)
    return {
        model: {level: levels[level] for level in (EASY, HARD)}
        for model, levels in sorted(found.items())
        if HARD in levels
    }


@dataclass(frozen=True)
class Ended:
    """One session, which is the model that served it, how it ended and what it cost."""

    model: str
    level: str
    solved: bool
    cost_usd: float
    tried: bool = False


@dataclass
class Install:
    """The sessions of a new install, which `play` sends through the router by one rule."""

    entries: dict[str, CatalogEntry]
    records: Records
    roles: dict[str, tuple[CanonicalRequest, str]] = field(
        default_factory=lambda: dict[str, tuple[CanonicalRequest, str]]()
    )
    mix: list[str] = field(default_factory=lambda: list[str]())

    @classmethod
    def of(cls, catalog: Catalog, records: Records, tasks: Sequence[Task]) -> Install:
        install = cls({m: catalog.entries[m] for m in records}, records)
        for task in tasks:
            request = request_of(task)
            role = prompt_family(request)
            install.roles.setdefault(role, (request, str(task.level)))
            install.mix.append(role)
        return install

    def tokens(self, model: str, level: str) -> int:
        """The prompt length at which the router's estimate of a step is what a step cost the model
        in the published runs, because the replay has no gateway to count tokens for it. It is one
        token when the output that the catalog expects costs more than the whole step did."""
        # A price a token holds up to 100,000 of them at least, and no step of these was as long.
        entry, many = self.entries[model], 10_000
        output = entry.output_tokens_for(STEP_TASK)
        nothing = decision_cost(entry, False, 0, output)
        each = (decision_cost(entry, False, many, output) - nothing) / many
        return max(1, round((self.records[model][level].step_usd - nothing) / each))

    def order(self, seed: int, sessions: int) -> list[tuple[str, float]]:
        """The role and the luck of each session, where every `len(mix)` of them are the whole mix."""
        rng = random.Random(f"{seed}:sessions")
        roles: list[str] = []
        while len(roles) < sessions:
            roles += rng.sample(self.mix, len(self.mix))
        return [(role, rng.random()) for role in roles[:sessions]]

    def play(self, rule: Rule, seed: int, sessions: int) -> list[Ended]:
        prior = ruled_prior(self.entries, PriorConfig())
        policy = BUILTIN_POLICIES[rule.policy]
        models = list(self.entries)
        router = Router(
            classifier=TaskClassifier(),
            predictor=prior,
            pool_size=len(models) if rule.any_trial else 1,
        )
        candidates = {
            m: Candidate(m, e, (Backend(m.partition("/")[0], False),))
            for m, e in self.entries.items()
        }
        lengths = {level: {m: self.tokens(m, level) for m in models} for level in (EASY, HARD)}
        ended: list[Ended] = []
        for n, (role, luck) in enumerate(self.order(seed, sessions)):
            request, level = self.roles[role]
            left = [
                m
                for m in models
                if not rule.ends_serving
                or prior.estimate(m, STEP_TASK, role).failures < rule.max_failures
            ]
            decision = router.decide(
                DecisionInput(
                    req=request,
                    candidates=tuple(candidates[m] for m in left or models),
                    raw_tokens=lengths[level],
                    exact_tokens=frozenset(models),
                    limits=Limits(),
                    policy_name="replay",
                    policy=policy,
                    policies={"replay": policy},
                    output_reserve=dict.fromkeys(models, MAX_OUTPUT_TOKENS),
                    floor=rule.floor,
                    serving=rule.serving,
                    task_hint=STEP_TASK,
                    epsilon=rule.epsilon,
                    max_failures=rule.max_failures,
                ),
                Snapshot(taken_at="replay", lambda_=LAMBDA),
                request_rng(f"session-{n}", seed),
            )
            record = self.records[decision.model][level]
            solved = luck < record.rate
            prior.stats.add(
                model=decision.model,
                task=STEP_TASK,
                family=role,
                label=float(solved),
                session=str(n),
            )
            ended.append(
                Ended(decision.model, level, solved, record.session_usd, decision.explored)
            )
        return ended

    def alone(self, model: str, seed: int, sessions: int) -> list[Ended]:
        """The same sessions served by one model, with luck of its own, as a second run of the same
        tasks would have."""
        rng = random.Random(f"{seed}:alone")
        out: list[Ended] = []
        for role, _ in self.order(seed, sessions):
            level = self.roles[role][1]
            record = self.records[model][level]
            out.append(Ended(model, level, rng.random() < record.rate, record.session_usd))
        return out


def failed(ended: Iterable[Ended]) -> int:
    return sum(not e.solved for e in ended)


def cost(ended: Iterable[Ended]) -> float:
    return sum(e.cost_usd for e in ended)


def beats(cost_usd: float, failures: int, single_usd: float, single_failures: int) -> bool:
    """Whether a router beats the best single model on the same tasks, by the live test's rule."""
    return cost_usd <= (1 - SAVING) * single_usd and failures <= single_failures + FEWER


def describe(runs: Sequence[Sequence[Ended]]) -> dict[str, Any]:
    """What the sessions of many draws came to, on average and in the draws at either end."""
    n = sum(len(run) for run in runs)
    costs = sorted(cost(run) / len(run) for run in runs)
    failures = sorted(failed(run) for run in runs)
    last = len(runs) - 1 - int(LOW_TAIL * len(runs))
    by_level: dict[str, dict[str, float]] = {EASY: {}, HARD: {}}
    for run in runs:
        for e in run:
            by_level[e.level][e.model] = by_level[e.level].get(e.model, 0.0) + 1
    return {
        "solved": 1 - sum(failures) / n,
        "failed": sum(failures) / len(runs),
        "failed_high": failures[last],
        "cost_per_session_usd": sum(costs) / len(runs),
        "cost_low_usd": costs[int(LOW_TAIL * len(runs))],
        "cost_high_usd": costs[last],
        "tried": sum(e.tried for run in runs for e in run) / len(runs),
        "served_by": {
            level: {m: c / sum(counts.values()) for m, c in sorted(counts.items())}
            for level, counts in by_level.items()
        },
    }


def _play(job: tuple[Install, Rule | None, range, int]) -> list[list[Ended]]:
    install, rule, seeds, sessions = job
    if rule is None:
        return [install.alone(SINGLE, seed, sessions) for seed in seeds]
    return [install.play(rule, seed, sessions) for seed in seeds]


def run_cold_start(
    catalog: Catalog,
    results: Path,
    tasks: Sequence[Task],
    *,
    rules: Mapping[str, Rule] = RULES,
    draws: int = DRAWS,
    workers: int | None = None,
    root: Path = Path("results"),
) -> dict[str, Any]:
    """Play every rule on the same sessions, `draws` times, in several processes unless `workers`
    is one, which changes how long it takes and nothing else."""
    records = read_records(results)
    install = Install.of(catalog, records, tasks)
    levels = [level for _, level in install.roles.values()]
    if sorted(set(levels)) != [EASY, HARD] or len(tasks) != FIRST:
        raise ValueError(
            f"the tasks must be {FIRST} of AgentLoop's variants and hard tier together"
        )
    run = Run("cold-start", root=root, settings={"draws": draws, "tasks": len(tasks)})
    sessions = 2 * FIRST
    chunk = max(1, draws // 8)
    seeds = [range(i, min(i + chunk, draws)) for i in range(0, draws, chunk)]
    names = [None, *rules]
    jobs = [
        (install, None if name is None else rules[name], some, sessions)
        for name in names
        for some in seeds
    ]
    if workers == 1:
        played = [_play(job) for job in jobs]
    else:
        with ProcessPoolExecutor(workers or max(1, (os.cpu_count() or 2) - 2)) as pool:
            played = list(pool.map(_play, jobs))
    runs = {
        name: [r for part in played[i * len(seeds) : (i + 1) * len(seeds)] for r in part]
        for i, name in enumerate(names)
    }
    single = [r[:FIRST] for r in runs.pop(None)]
    # A list, because a saved summary sorts the names of a mapping.
    found: list[dict[str, Any]] = []
    for name, ended in runs.items():
        assert name is not None
        rule = rules[name]
        first = [r[:FIRST] for r in ended]
        blocks = range(BLOCK, sessions + 1, BLOCK)
        row: dict[str, Any] = {
            "rule": name,
            "says": rule.says,
            "policy": rule.policy,
            "floor": rule.floor,
            "proof": rule.serving.proof,
            "start": rule.serving.start,
            "tries": rule.epsilon,
            "first": describe(first),
            "next": describe([r[FIRST:] for r in ended]),
            "beats_single": sum(
                beats(cost(a), failed(a), cost(b), failed(b))
                for a, b in zip(first, single, strict=True)
            )
            / draws,
            "curve": {
                f"to_{end}": {
                    k: v
                    for k, v in describe([r[end - BLOCK : end] for r in ended]).items()
                    if k in ("solved", "cost_per_session_usd")
                }
                for end in blocks
            },
        }
        found.append(row)
    run.raw(found)
    metrics: dict[str, Any] = {
        "draws": draws,
        "sessions": {
            "first": FIRST,
            "all": sessions,
            "block": BLOCK,
            "easy_roles": levels.count(EASY),
            "easy": sum(install.roles[role][1] == EASY for role in install.mix),
            "hard": sum(install.roles[role][1] == HARD for role in install.mix),
        },
        "records": {
            model: {
                "easy" if level == EASY else "hard": {
                    **asdict(record),
                    "rate": record.rate,
                    "cost_per_session_usd": record.session_usd,
                }
                for level, record in by_level.items()
            }
            for model, by_level in records.items()
        },
        "single": {"model": SINGLE, **describe(single)},
        "beating": {"saving": SAVING, "fewer": FEWER},
        "rules": found,
    }
    summary = run.finish("simulated", metrics, environment_=environment())
    write_report(run.folder, summary)
    return summary
