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

An empty ledger and work that a cheap model can do are only one way to begin,
so four rules also play the two situations in which a review found that the
rule of `v1.2.0` overspends (M39). In one no model reaches the floor, on
sessions of tau-bench's three domains, and in the other a cheaper model
arrives after a dearer one has proved itself. Three more situations say what
the rule that every app gets now costs where only a dearer model is good
enough. The four rules are that of `v1.2.0`, the one that its review proposed,
that of `v1.2.1` and the default.

None of those shows what the router does once what it has learned stops being
true, so a last set of situations changes a model on the way (ADR 0054). The cheap
model that serves the easy roles gets worse after 300 or 1,500 good sessions,
or it gets better at the hard role after 600 sessions in which it failed that.
Three more situations say what it costs to forget where nothing changes, which
are a longer fresh install and cheap models that solve 88% of the easy tasks,
barely more than the floor asks for, on a quiet install and on a busy one.

A label also fades with age, so every session has a time. An install has five
sessions a day, unless a situation says otherwise, so the 90 days that a label
counts for hold 450 of them.

In all of this a role sends the same prompt every time, which few apps do, so
the default rule also plays a fresh install whose prompts hold a customer's
name, a written date or text that was looked up (ADR 0056). The module
`changing_prompts.py` makes them, and the replay says how many names the router
has for the roles in the end and how often one name stood for two roles.
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
from itertools import takewhile
from pathlib import Path
from typing import Any

from switchyard.agentloop.runner import MAX_OUTPUT_TOKENS
from switchyard.agentloop.tasks import Task
from switchyard.bench.changing_prompts import PROMPTS, Prompts
from switchyard.bench.labels import STEP_TASK, agent_request, request_of
from switchyard.bench.publish import write_report
from switchyard.bench.runs import Run, environment
from switchyard.core.clock import utc_iso
from switchyard.core.config import PriorConfig, ServingConfig
from switchyard.core.rng import request_rng
from switchyard.core.snapshot import Snapshot
from switchyard.core.types import CanonicalRequest
from switchyard.cost.catalog import Catalog, CatalogEntry
from switchyard.execution.roles import NewRoleWatch
from switchyard.routing.constraints import Backend, Candidate, Limits
from switchyard.routing.engine import DecisionInput, Router, decision_cost
from switchyard.routing.features import prompt_family
from switchyard.routing.policies.simple import Scored, Serving
from switchyard.routing.predictors.prior import ruled_prior
from switchyard.routing.recognize import Recognizer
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
# Both published halves of the test on tau-bench, in which three models played alone (ADR 0051), the
# dearer ones that `switchyard config init` writes beside those three, which nobody played there, and
# the sessions of each of its three domains, which are three roles.
TAU_RUNS = ("tau-bench-learn", "tau-bench")
FABLE = "anthropic/claude-fable-5-2"
# The cheapest model, which ends up with the easy roles, so it is the one that changes in M40.
LUNA = "openai/gpt-6-luna"
DEARER = (
    "openai/gpt-6.2-sol",
    "anthropic/claude-sonnet-5-5",
    "anthropic/claude-opus-5-5",
    "openai/gpt-6.2-astra",
    FABLE,
)
TAU_SESSIONS = 100
# How the sessions are split, which are as many as the live test has and as many again.
FIRST = 300
BLOCK = 50
DRAWS = 200
LOW_TAIL = 0.05
# When the first session of every install begins, and how many follow in a day.
BEGIN = datetime(2026, 1, 1, tzinfo=UTC)
A_DAY = 5
# Quality per dollar, as the example config starts it, which only 'balanced' uses.
LAMBDA = 40.0

CHEAPEST = ServingConfig(proof="own", start=0.80, below_reference=0.06)
OWN = ServingConfig(proof="own", start=0.80, below_reference=None)
GUESS = ServingConfig(proof="any", start=0.80, below_reference=None)
RELEASED = ServingConfig(proof="any", start=None, below_reference=None)
# How labels counted until `v1.2.1`, which forgot none, and how they count since.
KEEPS = PriorConfig(max_labels=None, max_age_days=None)
FADES = PriorConfig(max_labels=30, max_age_days=90)


@dataclass(frozen=True)
class Rule:
    """Which model serves a role and which it tries, as the config of one app would say it."""

    says: str
    policy: str = "economy"
    floor: float = 0.85
    serving: ServingConfig = field(default_factory=lambda: OWN)
    prior: PriorConfig = field(default_factory=lambda: KEEPS)
    epsilon: float = 0.0
    max_failures: float = 2.0
    # Three variants that no config offers, which are a trial of any model that is worth one, with
    # the same chance, the limit on failures for the model that serves as well, and a floor that
    # drops as soon as the reference model is ruled out, whatever a dearer model has proved.
    any_trial: bool = False
    ends_serving: bool = False
    drops_at_once: bool = False


RULES: Mapping[str, Rule] = {
    "released": Rule("the rule of `v1.1.0`, without trials", "balanced", serving=RELEASED),
    "serve": Rule("the rule of `v1.2.0`, without trials"),
    "serve_try": Rule("the rule of `v1.2.0`, with trials", epsilon=0.10),
    "by_utility": Rule("own labels, with trials", "balanced", epsilon=0.10),
    "any_trial": Rule("trials of any cheaper model", epsilon=0.10, any_trial=True),
    "ends_serving": Rule("two failures end serving as well", epsilon=0.10, ends_serving=True),
    "serve_try_75": Rule("own labels, with trials", floor=0.75, epsilon=0.10),
    "guess_counts": Rule("the guess counts, with trials", floor=0.75, serving=GUESS, epsilon=0.10),
    "at_once": Rule("a floor that drops at once", serving=CHEAPEST, drops_at_once=True),
    "at_once_try": Rule(
        "a floor that drops at once, with trials",
        serving=CHEAPEST,
        epsilon=0.10,
        drops_at_once=True,
    ),
    "cheapest": Rule("the rule of `v1.2.1`, without trials", serving=CHEAPEST),
    "cheapest_try": Rule("the rule of `v1.2.1`, with trials", serving=CHEAPEST, epsilon=0.10),
    "fading": Rule("the default, without trials", serving=CHEAPEST, prior=FADES),
    "fading_try": Rule("the default, with trials", serving=CHEAPEST, prior=FADES, epsilon=0.10),
}


# The rules that play every situation, without trials and with them, which are that of `v1.2.0`, the
# one that its review proposed, that of `v1.2.1` and the one that every app gets.
COMPARED = (
    ("serve", "serve_try"),
    ("at_once", "at_once_try"),
    ("cheapest", "cheapest_try"),
    ("fading", "fading_try"),
)
# What the owner asked of the rule before it was written, beside the best single model. Its cost
# without trials and with them, the points of solved tasks that it may lose where no model reaches
# the floor, and the tasks that a fresh install may fail beyond those of the rule of `v1.2.0`.
MOST_OFF, MOST_ON, MOST_POINTS, MOST_TASKS = 1.10, 1.00, 5.0, 3.0
# What the owner asked of the rule that forgets (ADR 0054). The failures after which a role leaves a
# model that got worse, in the median and in the worst twentieth of the roles, how much more than
# under the rule of `v1.2.1` a fresh install may cost and how many more sessions it may fail, and
# the share of a role that a model serves once it has become good and its old failures have lapsed.
LEAVES, LEAVES_LATE, MORE_COST, MORE_FAILED, COMES_BACK = 7.0, 9.0, 1.03, 6.0, 0.50


@dataclass(frozen=True)
class Situation:
    """What an install has behind it when its 300 sessions begin, and the work that they bring."""

    says: str
    # The share of tau-bench's tasks that the models nobody played there are taken to solve, or None
    # for sessions of the same mix as a fresh install's.
    tau: float | None = None
    # The only provider it has a key for in the sessions before those that count, and how many.
    key: str | None = None
    before: int = 0
    # The model that its ledger knows already, and how many solved sessions of each role it holds.
    ledger: tuple[str, int] | None = None
    # The model that its app names as its reference, or None for the default.
    reference: str | None = None
    # Whether a review found that the rule of `v1.2.0` overspends here, so that the new one has to
    # meet the owner's limits, where the others only say what it does.
    reviewed: bool = True


SITUATIONS: Mapping[str, Situation] = {
    "no_model_75": Situation("No model reaches the floor, and the dearer ones solve 75%", tau=0.75),
    "no_model_80": Situation("No model reaches the floor, and the dearer ones solve 80%", tau=0.80),
    "late_key": Situation(
        "An OpenAI key joins an Anthropic one after 60 sessions", key="anthropic", before=60
    ),
    "old_ledger": Situation(
        "The ledger of `v1.1.0` knows Claude Fable 5.2 alone", ledger=(FABLE, 10)
    ),
    "dearer_better": Situation("The dearer models solve 95%", tau=0.95, reviewed=False),
    "dearer_named": Situation(
        "The dearer models solve 95%, and the app names Claude Sonnet 5.5 as its reference",
        tau=0.95,
        reference=LIKE,
        reviewed=False,
    ),
    "dearer_proved": Situation(
        "The dearer models solve 95%, and an OpenAI key joins an Anthropic one after 60 sessions",
        tau=0.95,
        key="anthropic",
        before=60,
        reviewed=False,
    ),
}


@dataclass(frozen=True)
class Change:
    """A model that stops doing what the router has learned of it, or cheap models that are only
    nearly good enough, which say what it is worth to forget old labels and what it costs (ADR 0054)."""

    says: str
    # How many sessions come before the change, which only teach the router, and how many after it.
    before: int = 0
    after: int = 900
    # The level whose tasks Luna does differently from then on, and the share that it then solves,
    # or None when nothing changes, and whether that is more than it did before.
    level: str = EASY
    solves: float | None = None
    better: bool = False
    # The share of the easy tasks that the models cheaper than the best single one solve from the
    # first session on, or None for what they did in the published runs.
    cheap: float | None = None
    # How many sessions the install has in a day.
    a_day: int = A_DAY

    def install(self, fresh: Install) -> Install:
        """The fresh install with the records that this situation gives its models."""
        records = fresh.records
        if self.cheap is not None:
            limit = records[SINGLE][EASY].session_usd
            cheaper = [m for m, r in records.items() if r[EASY].session_usd < limit]
            records = solving(records, cheaper, EASY, self.cheap)
        later = None if self.solves is None else solving(records, [LUNA], self.level, self.solves)
        return replace(fresh, records=records, later=later, before=self.before, a_day=self.a_day)


CHANGES: Mapping[str, Change] = {
    **{
        f"worse_{before}_{round(100 * solves)}": Change(
            f"GPT-6 Luna drops to {solves:.0%} on the easy roles after {before:,} good sessions",
            before=before,
            after=600,
            solves=solves,
        )
        for before in (300, 1500)
        for solves in (0.0, 0.5, 0.7)
    },
    "better": Change(
        "GPT-6 Luna starts to solve 99% of the hard role after 600 sessions",
        before=600,
        level=HARD,
        solves=0.99,
        better=True,
    ),
    "nearly": Change("The cheap models solve 88% of the easy tasks", cheap=0.88),
    "nearly_busy": Change(
        "The cheap models solve 88% of the easy tasks, with 50 sessions a day",
        after=4500,
        cheap=0.88,
        a_day=10 * A_DAY,
    ),
    "fresh": Change("A fresh install, where nothing changes"),
}
# The rules that play them, which are that of `v1.2.1` and the default, both with trials, because a
# role comes back to a model that it has left only through them.
CHANGED = ("cheapest_try", "fading_try")
# The rule that plays the prompts that change, which is the default as `switchyard config init`
# leaves it once an app lets the router try cheaper models.
PROMPTED = "fading_try"
# What the owner asked of the default when a prompt holds a name or a date, which is beside an app
# whose prompts never change, and where no session may count for the role of another.
BESIDE: Mapping[str, str] = {
    "same": "same",
    "name": "same",
    "date": "same",
    "six_same": "six_same",
    "six_name": "six_same",
    "six_date": "six_same",
}
CHANGES_FAILED = 3.0
CHANGES_COST = 1.05
# The prompts that nothing can match, and the session by which the owner asked for a warning, and
# those that never change, for which there must be none.
UNMATCHED = "anew"
WARNED_BY = 100
FIXED = ("same", "named", "six_same", "six_close", "thirty_same")
# The ways in which the router may know the role of a prompt there, which are that of `v1.2.1` and
# the default.
WHOLE, STABLE = "whole", "stable"
WAYS: Mapping[str, str] = {
    WHOLE: "a hash of the whole prompt",
    STABLE: "what stays the same in it",
}


@dataclass(frozen=True)
class Record:
    """What a model did alone on the tasks of one level, over all the runs that played it, where
    the level of a tau-bench task is its domain."""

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


def solving(records: Records, models: Sequence[str], level: str, share: float) -> Records:
    """The same records but for some models, which solve this share of a level's tasks instead, for
    what a session with them cost before."""
    found = {model: dict(levels) for model, levels in records.items()}
    for model in models:
        was = found[model][level]
        found[model][level] = Record(
            round(1000 * share),
            1000,
            1000 * was.session_usd,
            1000 * was.steps / was.tasks,
            assumed=True,
        )
    return found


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


def tau_records(root: Path, catalog: Catalog, loop: Records, solved: float) -> Records:
    """Each model's record on tau-bench by domain, where the models that nobody played there are
    taken to solve `solved` of its tasks.

    A session with one of those is taken to cost what the best single model's did there, times how
    much more it cost on AgentLoop's hard tasks, or by its list price when it never played them.
    """
    found: Records = {}
    for run in TAU_RUNS:
        summary: dict[str, Any] = json.loads((root / run / "summary.json").read_text())
        for arm in summary["metrics"]["arms"]:
            if not arm.get("alone"):
                continue  # The router played this one.
            domains = found.setdefault(arm["arm"], {})
            for part in arm["domains"]:
                steps = sum(part["steps_by_model"].values())
                done = (part["passed"], part["tasks"], part["cost_usd"], steps)
                domains[part["domain"]] = domains.get(part["domain"], Record()).plus(*done)
    list_price = {m: float(catalog.entries[m].price.input_per_mtok or 0) for m in (SINGLE, *DEARER)}
    for model in DEARER:
        if model in loop:
            dearer = loop[model][HARD].session_usd / loop[SINGLE][HARD].session_usd
        else:
            dearer = list_price[model] / list_price[SINGLE]
        found[model] = {
            domain: Record(
                round(1000 * solved),
                1000,
                1000 * dearer * played.session_usd,
                1000 * played.steps / played.tasks,
                assumed=True,
            )
            for domain, played in found[SINGLE].items()
        }
    return dict(sorted(found.items()))


class _DropsAtOnce(Serving):
    """The rule as the review of `v1.2.0` proposed it."""

    def beside(self, reference: Scored, scored: Sequence[Scored]) -> Serving:
        found = super().beside(reference, scored)
        if found.reference is not None or found.lowered:
            return found
        return replace(found, start=reference.q - (self.below or 0.0), lowered=True)


class _DropsAtOnceRouter(Router):
    @staticmethod
    def _serving(inp: DecisionInput, floor: float, source: str) -> Serving:
        return _DropsAtOnce(**vars(Router._serving(inp, floor, source)))


@dataclass(frozen=True)
class Ended:
    """One session, which is the model that served it, how it ended and what it cost."""

    model: str
    level: str
    solved: bool
    cost_usd: float
    tried: bool = False
    # The role it is a session of, and the policy's own pick, which a trial passes over.
    role: str = ""
    pick: str = ""
    # The name under which the router kept the record of that role, and whether the gateway warned
    # with this session that it can't recognize the roles of the app.
    known: str = ""
    warned: bool = False


@dataclass
class Install:
    """The sessions of an install, which `play` sends through the router by one rule."""

    entries: dict[str, CatalogEntry]
    records: Records
    roles: dict[str, tuple[CanonicalRequest, str]] = field(
        default_factory=lambda: dict[str, tuple[CanonicalRequest, str]]()
    )
    mix: list[str] = field(default_factory=lambda: list[str]())
    # What it has behind it when the sessions that count begin, as a `Situation` says.
    key: str | None = None
    before: int = 0
    ledger: tuple[str, int] | None = None
    reference: str | None = None
    # What its models do in the sessions that count, or None when that is what they did before.
    later: Records | None = None
    a_day: int = A_DAY
    # What its prompts hold that changes, or None when each role always sends the same one, and how
    # the router knows their roles.
    prompts: Prompts | None = None
    way: str = STABLE

    @classmethod
    def of(cls, catalog: Catalog, records: Records, tasks: Sequence[Task]) -> Install:
        install = cls({m: catalog.entries[m] for m in records}, records)
        for task in tasks:
            request = request_of(task)
            role = prompt_family(request)
            install.roles.setdefault(role, (request, str(task.level)))
            install.mix.append(role)
        return install

    @classmethod
    def on_tau(cls, catalog: Catalog, records: Records) -> Install:
        """An install whose three roles are tau-bench's domains, each with as many sessions."""
        install = cls({m: catalog.entries[m] for m in records}, records)
        for domain in sorted(records[SINGLE]):
            # The text only makes each domain a role of its own, because the replay itself tells the
            # router how long a prompt is and that it is a step of an agent.
            request = agent_request(domain, f"You serve the customers of tau-bench's {domain}.", "")
            role = prompt_family(request)
            install.roles[role] = (request, domain)
            install.mix += [role] * TAU_SESSIONS
        return install

    def after(self, situation: Situation) -> Install:
        return replace(
            self,
            key=situation.key,
            before=situation.before,
            ledger=situation.ledger,
            reference=situation.reference,
        )

    @property
    def levels(self) -> list[str]:
        return sorted({level for _, level in self.roles.values()})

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
        """The sessions that count, after those before them, which only teach the router."""
        prior = ruled_prior(self.entries, rule.prior)
        if self.ledger is not None:
            known, times = self.ledger
            for role in self.roles:
                for n in range(times):
                    prior.stats.add(
                        model=known,
                        task=STEP_TASK,
                        family=role,
                        label=1.0,
                        session=f"{role}-{n}",
                        at=utc_iso(BEGIN),
                    )
        policy = BUILTIN_POLICIES[rule.policy]
        every = list(self.entries)
        first = [m for m in every if self.key is None or m.startswith(f"{self.key}/")]
        router = (_DropsAtOnceRouter if rule.drops_at_once else Router)(
            classifier=TaskClassifier(),
            predictor=prior,
            pool_size=len(every) if rule.any_trial else 1,
        )
        candidates = {
            m: Candidate(m, e, (Backend(m.partition("/")[0], False),))
            for m, e in self.entries.items()
        }
        lengths = {level: {m: self.tokens(m, level) for m in every} for level in self.levels}
        recognizer, watch = Recognizer(), NewRoleWatch()
        ended: list[Ended] = []
        # The hard role is the first of them, so that it is the same one among prompts that change.
        every_role = sorted(self.roles, key=lambda role: self.roles[role][1] != HARD)
        for n, (role, luck) in enumerate(self.order(seed, self.before + sessions)):
            request, level = self.roles[role]
            now = BEGIN + timedelta(days=n / self.a_day)
            if self.prompts is not None:
                role, request = self.prompts.session(
                    role,
                    request,
                    every_role.index(role),
                    hard=level == HARD,
                    rng=random.Random(f"{seed}:{n}:prompt"),
                    now=now,
                )
            prior.stats.lapse(now.date())
            known, warned = prompt_family(request), False
            if self.way == STABLE:
                known, new = recognizer.role(request, now.date(), labels=prior.stats.sessions)
                told = watch.observe(request.app, str(n), new, now.date().isoformat())
                warned = told is not None
            models = first if n < self.before else every
            left = [
                m
                for m in models
                if not rule.ends_serving
                or prior.estimate(m, STEP_TASK, known).failures < rule.max_failures
            ]
            decision = router.decide(
                DecisionInput(
                    req=request,
                    candidates=tuple(candidates[m] for m in left or models),
                    raw_tokens={m: lengths[level][m] for m in models},
                    exact_tokens=frozenset(models),
                    limits=Limits(),
                    policy_name="replay",
                    policy=policy,
                    policies={"replay": policy},
                    output_reserve=dict.fromkeys(models, MAX_OUTPUT_TOKENS),
                    floor=rule.floor,
                    serving=rule.serving,
                    app_reference=self.reference,
                    task_hint=STEP_TASK,
                    role=known,
                    epsilon=rule.epsilon,
                    max_failures=rule.max_failures,
                ),
                Snapshot(taken_at="replay", lambda_=LAMBDA),
                request_rng(f"session-{n}", seed),
            )
            does = self.records if self.later is None or n < self.before else self.later
            record = does[decision.model][level]
            solved = luck < record.rate
            prior.stats.add(
                model=decision.model,
                task=STEP_TASK,
                family=known,
                label=float(solved),
                session=str(n),
                at=utc_iso(now),
            )
            pick = str(decision.trace["exploration"].get("greedy", decision.model))
            ended.append(
                Ended(
                    decision.model,
                    level,
                    solved,
                    record.session_usd,
                    decision.explored,
                    role,
                    pick,
                    known,
                    warned,
                )
            )
        return ended[self.before :]

    def alone(self, model: str, seed: int, sessions: int) -> list[Ended]:
        """The same sessions served by one model, with luck of its own, as a second run of the same
        tasks would have."""
        rng = random.Random(f"{seed}:alone")
        out: list[Ended] = []
        for role, _ in self.order(seed, self.before + sessions)[self.before :]:
            level = self.roles[role][1]
            record = self.records[model][level]
            out.append(Ended(model, level, rng.random() < record.rate, record.session_usd))
        return out


def failed(ended: Iterable[Ended]) -> int:
    return sum(not e.solved for e in ended)


def cost(ended: Iterable[Ended]) -> float:
    return sum(e.cost_usd for e in ended)


def beats(
    cost_usd: float,
    failures: int,
    single_usd: float,
    single_failures: int,
    *,
    saving: float = SAVING,
    fewer: int = FEWER,
) -> bool:
    """Whether a router beats the best single model on the same tasks, by the live test's rule."""
    return cost_usd <= (1 - saving) * single_usd and failures <= single_failures + fewer


def describe(runs: Sequence[Sequence[Ended]]) -> dict[str, Any]:
    """What the sessions of many draws came to, on average and in the draws at either end."""
    n = sum(len(run) for run in runs)
    costs = sorted(cost(run) / len(run) for run in runs)
    failures = sorted(failed(run) for run in runs)
    last = len(runs) - 1 - int(LOW_TAIL * len(runs))
    by_level: dict[str, dict[str, float]] = {}
    for run in runs:
        for e in run:
            counts = by_level.setdefault(e.level, {})
            counts[e.model] = counts.get(e.model, 0.0) + 1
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
            for level, counts in sorted(by_level.items())
        },
    }


def beside(runs: Sequence[Sequence[Ended]], single: Mapping[str, Any]) -> dict[str, Any]:
    """What a rule came to, and how that compares with the best single model on the same work."""
    found = describe(runs)
    alone = single["cost_per_session_usd"]
    return {
        **found,
        "times_single": found["cost_per_session_usd"] / alone,
        "times_low": found["cost_low_usd"] / alone,
        "times_high": found["cost_high_usd"] / alone,
        "points_fewer": 100 * (single["solved"] - found["solved"]),
    }


def failures_until_left(run: Iterable[Ended], level: str) -> list[int | None]:
    """How many sessions failed on each role of a level until the policy picked another model than
    Luna for it, or None where it never did. A role that Luna did not serve at first counts not."""
    roles: dict[str, list[Ended]] = {}
    for e in run:
        if e.level == level:
            roles.setdefault(e.role, []).append(e)
    found: list[int | None] = []
    for ended in roles.values():
        kept = list(takewhile(lambda e: e.pick == LUNA, ended))
        if kept:
            found.append(None if len(kept) == len(ended) else failed(kept))
    return found


def _left(runs: Sequence[Sequence[Ended]], level: str) -> dict[str, Any] | None:
    """How soon the roles leave a model that got worse, over all draws, or None without any role."""
    each = [n for run in runs for n in failures_until_left(run, level)]
    if not each:
        return None
    # A role that never left has seen more failures than any that did, so it counts as the worst.
    each.sort(key=lambda n: (n is None, n or 0))
    return {
        "roles": len(each),
        "median": each[len(each) // 2],
        "high": each[len(each) - 1 - int(LOW_TAIL * len(each))],
        "stayed": each.count(None) / len(each),
    }


def _serves(runs: Sequence[Sequence[Ended]], level: str) -> float:
    """The share of a level's sessions that Luna served."""
    served = [e.model == LUNA for run in runs for e in run if e.level == level]
    return sum(served) / len(served)


def changed(
    name: str, change: Change, played: Mapping[str | None, Sequence[Sequence[Ended]]]
) -> dict[str, Any]:
    """What the sessions after a change came to under each rule, where the key None is the best
    single model alone. The first of them are `FIRST`, as many as every other situation has."""
    alone, half = played[None], change.after // 2
    single, soon = describe(alone), describe([r[:FIRST] for r in alone])
    worse = change.solves is not None and not change.better
    return {
        "change": name,
        "says": change.says,
        "before": change.before,
        "after": change.after,
        "a_day": change.a_day,
        "solves": change.solves,
        "cheap": change.cheap,
        "single": {**single, "soon": soon},
        "rules": [
            {
                "rule": rule,
                "says": RULES[rule].says,
                **beside(runs, single),
                "soon": beside([r[:FIRST] for r in runs], soon),
                "left": _left(runs, change.level) if worse else None,
                "serves": {
                    "first_half": _serves([r[:half] for r in runs], change.level),
                    "second_half": _serves([r[half:] for r in runs], change.level),
                },
            }
            for rule, runs in played.items()
            if rule is not None
        ],
    }


def mixed(run: Iterable[Ended]) -> int:
    """How many sessions counted for a name under which the router kept more sessions of another
    role than of their own."""
    names: dict[str, dict[str, int]] = {}
    for e in run:
        roles = names.setdefault(e.known, {})
        roles[e.role] = roles.get(e.role, 0) + 1
    return sum(sum(roles.values()) - max(roles.values()) for roles in names.values())


def moved(runs: Sequence[Sequence[Ended]], others: Sequence[Sequence[Ended]]) -> int:
    """How many of the same sessions went to different models in two replays of them."""
    pairs = zip(runs, others, strict=True)
    return sum(a.model != b.model for x, y in pairs for a, b in zip(x, y, strict=True))


def prompted(way: str, runs: Sequence[Sequence[Ended]]) -> dict[str, Any]:
    """What an install came to whose prompts hold something that changes, by how the router knows
    their roles."""
    found = describe(runs)
    warned = [n for run in runs if (n := next((n for n, e in enumerate(run, 1) if e.warned), 0))]
    return {
        "way": way,
        "says": WAYS[way],
        "failed": found["failed"],
        "failed_high": found["failed_high"],
        "failed_last": describe([r[FIRST:] for r in runs])["failed"],
        "cost_per_session_usd": found["cost_per_session_usd"],
        "names": sum(len({e.known for e in run}) for run in runs) / len(runs),
        "mixed": sum(map(mixed, runs)) / len(runs),
        # The share of the installs that got the warning, and the last session with which it came.
        "warned": len(warned) / len(runs),
        "warned_by": max(warned, default=None),
    }


def _check(
    check: str, says: str, value: float | None, limit: float, *, how: str = "at most"
) -> dict[str, Any]:
    """One limit and whether it is met, where a value of None is a role that never leaves."""
    met = (
        value is not None
        and {
            "at most": value <= limit,
            "under": value < limit,
            "at least": value >= limit,
        }[how]
    )
    return {"check": check, "says": says, "value": value, "limit": limit, "how": how, "met": met}


def checks(
    rules: Sequence[Mapping[str, Any]], situations: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """What the owner asked of the default rule in the situations of the review of `v1.2.0` and on a
    fresh install, before that rule was written, and whether it does it (M39)."""
    found: list[dict[str, Any]] = []
    fresh = {r["rule"]: r["first"] for r in rules}
    for before, after in zip(COMPARED[0], COMPARED[-1], strict=True):
        tries = after == COMPARED[-1][1]
        for s in (s for s in situations if s["reviewed"]):
            r = next(r for r in s["rules"] if r["rule"] == after)
            says, name = f"{s['says']}, {RULES[after].says}", f"{s['situation']}_{after}"
            limit, how = (MOST_ON, "under") if tries else (MOST_OFF, "at most")
            found.append(_check(f"{name}_cost", f"{says}, cost", r["times_single"], limit, how=how))
            if s["assumed"]:
                fewer = r["points_fewer"]
                found.append(_check(f"{name}_solved", f"{says}, points fewer", fewer, MOST_POINTS))
        if before in fresh and after in fresh:
            was, now = fresh[before], fresh[after]
            says, name = f"A fresh install, {RULES[after].says}", f"fresh_{after}"
            cost_usd = now["cost_per_session_usd"] / was["cost_per_session_usd"]
            found.append(_check(f"{name}_cost", f"{says}, cost beside `v1.2.0`", cost_usd, 1.0))
            more = now["failed"] - was["failed"]
            says = f"{says}, tasks failed beyond `v1.2.0`"
            found.append(_check(f"{name}_failed", says, more, MOST_TASKS))
    return found


def fading_checks(changes: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """What the owner asked of the default rule once labels fade, and whether it does it (ADR 0054)."""
    found: list[dict[str, Any]] = []
    for change in changes:
        name, says = change["change"], change["says"]
        was, now = (next(r for r in change["rules"] if r["rule"] == rule) for rule in CHANGED)
        if now["left"] is not None:
            soon, late = now["left"]["median"], now["left"]["high"]
            found += [
                _check(f"{name}_median", f"{says}, failures in the median", soon, LEAVES),
                _check(
                    f"{name}_high", f"{says}, failures in the worst twentieth", late, LEAVES_LATE
                ),
            ]
        elif change["solves"] is not None:
            share = now["serves"]["second_half"]
            says = f"{says}, its share of that role once the old failures have lapsed"
            found.append(_check(f"{name}_serves", says, share, COMES_BACK, how="at least"))
        elif change["cheap"] is None:
            cost_usd = now["cost_per_session_usd"] / was["cost_per_session_usd"]
            more = now["failed"] - was["failed"]
            found.append(
                _check(f"{name}_cost", f"{says}, cost beside `v1.2.1`", cost_usd, MORE_COST)
            )
            says = f"{says}, sessions failed beyond `v1.2.1`"
            found.append(_check(f"{name}_failed", says, more, MORE_FAILED))
    return found


def prompt_checks(prompts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """What the owner asked of the way in which the router knows a role, and whether it does it."""
    found: list[dict[str, Any]] = []
    known = {
        p["prompts"]: {**next(w for w in p["ways"] if w["way"] == STABLE), **p} for p in prompts
    }
    for name, beside in BESIDE.items():
        if name not in known or beside not in known:
            continue
        now, fixed, says = known[name], known[beside], known[name]["says"]
        if name != beside:
            more = now["failed"] - fixed["failed"]
            times = now["cost_per_session_usd"] / fixed["cost_per_session_usd"]
            alike = "the same prompt every time"
            found += [
                _check(
                    f"{name}_more", f"{says}, sessions failed beyond {alike}", more, CHANGES_FAILED
                ),
                _check(f"{name}_cost", f"{says}, cost beside {alike}", times, CHANGES_COST),
            ]
        else:
            says_moved = f"{says}, sessions that another model serves than under `v1.2.1`"
            found.append(_check(f"{name}_moved", says_moved, now["moved"], 0))
        says_mixed = f"{says}, sessions that count for another role"
        found.append(_check(f"{name}_mixed", says_mixed, now["mixed"], 0))
    if (now := known.get(UNMATCHED)) is not None:
        says = f"{now['says']}, installs that get the warning"
        found.append(_check(f"{UNMATCHED}_warned", says, now["warned"], 1, how="at least"))
        says = f"{now['says']}, the last session with which it comes"
        found.append(_check(f"{UNMATCHED}_warned_by", says, now["warned_by"], WARNED_BY))
    for name in FIXED:
        if (now := known.get(name)) is not None:
            says = f"{now['says']}, installs that get the warning"
            found.append(_check(f"{name}_warned", says, now["warned"], 0))
    return found


def _records(records: Records, names: Mapping[str, str] | None = None) -> dict[str, Any]:
    return {
        model: {
            (names or {}).get(level, level): {
                **asdict(record),
                "rate": record.rate,
                "cost_per_session_usd": record.session_usd,
            }
            for level, record in by_level.items()
        }
        for model, by_level in records.items()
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
    situations: Mapping[str, Situation] = SITUATIONS,
    changes: Mapping[str, Change] = CHANGES,
    prompts: Mapping[str, Prompts] = PROMPTS,
    draws: int = DRAWS,
    workers: int | None = None,
    root: Path = Path("results"),
) -> dict[str, Any]:
    """Play every rule on the same sessions, `draws` times, those to compare in each situation and
    after each change, and the default with prompts that change, in several processes unless
    `workers` is one, which changes how long it takes and nothing else."""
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
    installs: dict[str | None, Install] = {None: install}
    for name, situation in situations.items():
        start = install
        if situation.tau is not None:
            start = Install.on_tau(catalog, tau_records(results, catalog, records, situation.tau))
        installs[name] = start.after(situation)
    compared = [name for pair in COMPARED for name in pair if name in rules]
    fading = [name for name in CHANGED if name in rules]
    plays: list[tuple[str | None, str | None]] = [
        (where, name) for where in installs for name in (None, *(compared if where else rules))
    ]
    lengths: dict[str | None, int] = {**dict.fromkeys(installs, FIRST), None: sessions}
    for name, change in changes.items():
        installs[name], lengths[name] = change.install(install), change.after
        plays += [(name, rule) for rule in (None, *fading)]
    asked = [(name, way) for name in prompts for way in WAYS] if PROMPTED in rules else []
    for name, way in asked:
        where = f"{name} by {way}"
        installs[where] = replace(install, prompts=prompts[name], way=way)
        lengths[where] = sessions
        plays.append((where, PROMPTED))
    jobs = [
        (installs[where], rules[name] if name else None, some, lengths[where])
        for where, name in plays
        for some in seeds
    ]
    if workers == 1:
        played = [_play(job) for job in jobs]
    else:
        with ProcessPoolExecutor(workers or max(1, (os.cpu_count() or 2) - 2)) as pool:
            played = list(pool.map(_play, jobs))
    runs = {
        play: [r for part in played[i * len(seeds) : (i + 1) * len(seeds)] for r in part]
        for i, play in enumerate(plays)
    }
    single = [r[:FIRST] for r in runs[None, None]]
    # A list, because a saved summary sorts the names of a mapping.
    found: list[dict[str, Any]] = []
    for name, rule in rules.items():
        ended = runs[None, name]
        first = [r[:FIRST] for r in ended]
        blocks = range(BLOCK, sessions + 1, BLOCK)
        row: dict[str, Any] = {
            "rule": name,
            "says": rule.says,
            "policy": rule.policy,
            "floor": rule.floor,
            "proof": rule.serving.proof,
            "start": rule.serving.start,
            "below_reference": rule.serving.below_reference,
            "max_labels": rule.prior.max_labels,
            "max_age_days": rule.prior.max_age_days,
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
    met: list[dict[str, Any]] = []
    for where, situation in situations.items():
        alone = describe(runs[where, None])
        met.append(
            {
                "situation": where,
                "says": situation.says,
                "reviewed": situation.reviewed,
                "before": situation.before,
                "known": situation.ledger[1] if situation.ledger else 0,
                "assumed": situation.tau,
                "reference": situation.reference,
                "records": _records(installs[where].records) if situation.tau else None,
                "single": alone,
                "rules": [
                    {"rule": name, "says": rules[name].says, **beside(runs[where, name], alone)}
                    for name in compared
                ],
            }
        )
    after = [
        changed(name, change, {rule: runs[name, rule] for rule in (None, *fading)})
        for name, change in changes.items()
    ]
    spoken = [
        {
            "prompts": name,
            "says": held.says,
            "ways": [prompted(way, runs[f"{name} by {way}", PROMPTED]) for way in WAYS],
            "moved": moved(*(runs[f"{name} by {way}", PROMPTED] for way in WAYS)),
        }
        for name, held in prompts.items()
        if asked
    ]
    run.raw([*found, *met, *after, *spoken])
    metrics: dict[str, Any] = {
        "draws": draws,
        "sessions": {
            "first": FIRST,
            "all": sessions,
            "block": BLOCK,
            "easy_roles": levels.count(EASY),
            "easy": sum(install.roles[role][1] == EASY for role in install.mix),
            "hard": sum(install.roles[role][1] == HARD for role in install.mix),
            "a_day": A_DAY,
        },
        "records": _records(records, {EASY: "easy", HARD: "hard"}),
        "single": {"model": SINGLE, **describe(single)},
        "beating": {"saving": SAVING, "fewer": FEWER},
        "rules": found,
        "situations": met,
        "changes": after,
        "prompts": spoken,
        "checks": checks(found, met) if set(COMPARED[-1]) <= set(rules) else [],
        "fading_checks": fading_checks(after) if set(CHANGED) <= set(rules) else [],
        "prompt_checks": prompt_checks(spoken),
        "limits": {
            "without": MOST_OFF,
            "with": MOST_ON,
            "points": MOST_POINTS,
            "tasks": MOST_TASKS,
            "leaves": LEAVES,
            "leaves_late": LEAVES_LATE,
            "more_cost": MORE_COST,
            "more_failed": MORE_FAILED,
            "comes_back": COMES_BACK,
            "changes_failed": CHANGES_FAILED,
            "changes_cost": CHANGES_COST,
            "warned_by": WARNED_BY,
        },
    }
    summary = run.finish("simulated", metrics, environment_=environment())
    write_report(run.folder, summary)
    return summary
