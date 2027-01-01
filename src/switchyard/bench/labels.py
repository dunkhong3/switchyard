"""How much evidence the router should need before it trusts an agent role's own record (M32).

An agent that reports how its tasks ended teaches the router which model each
of its roles needs, and `router.prior` in the config says how much it takes.
This compares settings for free, on tasks of AgentLoop that several models
have each played alone and whose results are published. It labels every step
of a session with how its task ended, as an app would, and then asks the real
router, under the 'economy' policy, which model it would send other tasks of
the same role to, and adds up what that model did on them. A role here is a
prompt family, and a session goes whole to one model, because the router
knows the same at each of its steps.

It asks two questions. The first learns from a random half of each role's
tasks and tests on the other half, which is how an app looks once it has
reported for a while. The second teaches the router everything about the
known roles and then shows it a new and harder one, a few sessions at a time,
which is when a record made of easier work misleads it most. Every setting
sees the same random draws. It only reads published results, so it calls no
model, and it is seeded, so `make reproduce` gets the same numbers again.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from switchyard.agentloop.runner import APP, MAX_OUTPUT_TOKENS, SYSTEM
from switchyard.agentloop.tasks import Task
from switchyard.agentloop.world import tool_specs
from switchyard.bench.publish import write_report
from switchyard.bench.runs import Run, environment
from switchyard.core.config import PolicyConfig, PriorConfig
from switchyard.core.snapshot import Snapshot
from switchyard.core.types import CanonicalRequest
from switchyard.cost.catalog import Catalog
from switchyard.providers.translate.openai_chat import parse_request
from switchyard.routing.constraints import Backend, Candidate, Limits
from switchyard.routing.engine import DecisionInput, Router
from switchyard.routing.features import prompt_family
from switchyard.routing.predictors.prior import PriorPredictor, ruled_prior
from switchyard.routing.tasks import TaskClassifier

STEP_TASK = "tool_step"
ECONOMY = PolicyConfig(type="economy", predictor="prior")
# How the router counted until v1.0.0, the same count with a lower bar, one label a session with
# the certainty of the whole task, then with the role's own, and last with no bar at all. None of
# them forgets a label, because this asks what a role's first labels are worth.
KEEPS = {"max_labels": None, "max_age_days": None}
RULES = (
    PriorConfig(count="request", family_min=20, family_certainty="task", **KEEPS),
    PriorConfig(count="request", family_min=10, family_certainty="task", **KEEPS),
    PriorConfig(count="session", family_min=4, family_certainty="task", **KEEPS),
    PriorConfig(count="session", family_min=4, family_certainty="own", **KEEPS),
    PriorConfig(count="session", family_min=1, family_certainty="own", **KEEPS),
)
FLOORS = (0.75, 0.85)
# How many sessions of the new role the router has seen when it is asked about the next one.
SEEN = (0, 1, 2, 3, 4, 6, 10)
DRAWS = 300
# The share of draws that did worse than the reported low end.
LOW_TAIL = 0.05


@dataclass(frozen=True)
class Played:
    """What one model did alone on one task."""

    passed: bool
    steps: int
    cost_usd: float


@dataclass
class Tally:
    """What the models that the router chose did over many draws."""

    solved: int = 0
    tasks: int = 0
    cost_usd: float = 0.0
    shares: list[float] | None = None

    def add(self, played: Sequence[Played]) -> None:
        self.solved += sum(p.passed for p in played)
        self.tasks += len(played)
        self.cost_usd += sum(p.cost_usd for p in played)

    def draw(self, played: Sequence[Played]) -> None:
        """Add one whole draw, whose own share counts towards the low end."""
        self.add(played)
        self.shares = [*(self.shares or []), sum(p.passed for p in played) / len(played)]

    def as_dict(self) -> dict[str, float]:
        out = {"solved": self.solved / self.tasks, "cost_per_task_usd": self.cost_usd / self.tasks}
        if self.shares:
            out["low"] = sorted(self.shares)[int(LOW_TAIL * len(self.shares))]
        return out


def rule_name(rule: PriorConfig) -> str:
    return f"{rule.count}-{rule.family_min}-{rule.family_certainty}"


def floor_name(floor: float) -> str:
    """A floor as a key that a doc's placeholder can hold, such as 'floor_75' for 0.75."""
    return f"floor_{round(100 * floor)}"


def read_results(
    folder: Path, models: Sequence[str], tasks: Sequence[Task]
) -> dict[str, dict[str, Played]]:
    """What each model did alone on each task, or `ValueError` when a model did not play one."""
    wanted = {t.id for t in tasks}
    found: dict[str, dict[str, Played]] = {m: {} for m in models}
    for path in sorted(folder.glob("*.json")):
        run: dict[str, Any] = json.loads(path.read_text())
        if run.get("model") not in found or run.get("policy") is not None:
            continue
        for row in run["results"]:
            if row["task"] in wanted:
                found[run["model"]][row["task"]] = Played(
                    bool(row["passed"]), int(row["steps"]), float(row["cost_usd"])
                )
    for model, played in found.items():
        if missing := len(wanted - played.keys()):
            raise ValueError(f"{folder} has no result of {model} alone for {missing} of the tasks")
    return found


def agent_request(name: str, system: str, says: str, tools: Sequence[str] = ()) -> CanonicalRequest:
    """The first request of an agent's session, whose system prompt and tools make its role."""
    body = {
        "model": "switchyard/economy",
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": says}],
        "tools": tool_specs(tuple(tools)),
        "max_tokens": MAX_OUTPUT_TOKENS,
    }
    at = datetime(2026, 1, 1, tzinfo=UTC)
    return parse_request(body, request_id=f"replay-{name}", received_at=at, app=APP)


def request_of(task: Task) -> CanonicalRequest:
    """The first request that AgentLoop sends for a task, whose prompt family is the agent's role."""
    return agent_request(task.id, SYSTEM, task.instruction, task.tools)


class Replay:
    """The published sessions as lessons for the router and as answers to what it chooses."""

    def __init__(
        self,
        catalog: Catalog,
        results: Mapping[str, Mapping[str, Played]],
        known: Sequence[Task],
        new: Sequence[Task],
    ) -> None:
        self.results = results
        self.entries = {m: catalog.entries[m] for m in results}
        self.candidates = tuple(
            Candidate(m, e, (Backend(m.partition("/")[0], False),)) for m, e in self.entries.items()
        )
        self.roles: dict[str, list[str]] = {}
        self.requests: dict[str, CanonicalRequest] = {}
        for task in [*known, *new]:
            request = request_of(task)
            role = prompt_family(request)
            self.requests.setdefault(role, request)
            self.roles.setdefault(role, []).append(task.id)
        self.new = prompt_family(request_of(new[0]))
        if self.roles[self.new] != [t.id for t in new]:
            raise ValueError("the new tasks must be one role that no known task has")

    def teach(self, prior: PriorPredictor, role: str, tasks: Sequence[str]) -> None:
        """Label every step that every model took on the tasks with how the task ended."""
        for model, played in self.results.items():
            for task in tasks:
                for _ in range(played[task].steps):
                    prior.stats.add(
                        model=model,
                        task=STEP_TASK,
                        family=role,
                        label=float(played[task].passed),
                        session=f"{model}:{task}",
                    )

    def choose(self, prior: PriorPredictor, role: str, floor: float) -> str:
        """The model that the router sends a session of the role to.

        Every model is given the same count of tokens, because the replay has
        no gateway to learn how each one counts them, so two models with the
        same prices cost the same and the better record decides between them.
        """
        request = self.requests[role]
        models = list(self.results)
        decision = Router(classifier=TaskClassifier(), predictor=prior).decide(
            DecisionInput(
                req=request,
                candidates=self.candidates,
                raw_tokens=dict.fromkeys(models, MAX_OUTPUT_TOKENS),
                exact_tokens=frozenset(models),
                limits=Limits(),
                policy_name="economy",
                policy=ECONOMY,
                policies={"economy": ECONOMY},
                output_reserve=dict.fromkeys(models, MAX_OUTPUT_TOKENS),
                floor=floor,
                task_hint=STEP_TASK,
            ),
            Snapshot(taken_at="replay"),
        )
        return decision.model

    def halves(self, rule: PriorConfig, floors: Sequence[float], draws: int, seed: int) -> Any:
        """Learn from a random half of each role's tasks and test on the other half."""
        rng = random.Random(seed)
        tallies = {floor: Tally() for floor in floors}
        for _ in range(draws):
            prior = ruled_prior(self.entries, rule)
            rest: dict[str, list[str]] = {}
            for role, tasks in self.roles.items():
                mixed = rng.sample(tasks, len(tasks))
                half = round(len(mixed) / 2)
                self.teach(prior, role, mixed[:half])
                rest[role] = mixed[half:]
            for floor, tally in tallies.items():
                chosen = {role: self.results[self.choose(prior, role, floor)] for role in rest}
                tally.draw([chosen[role][task] for role, tasks in rest.items() for task in tasks])
        return {floor_name(floor): tally.as_dict() for floor, tally in tallies.items()}

    def new_role(self, rule: PriorConfig, floors: Sequence[float], draws: int, seed: int) -> Any:
        """Teach the known roles whole, then the new one a few sessions at a time, testing on its rest."""
        rng = random.Random(seed)
        steps = [seen for seen in SEEN if seen < len(self.roles[self.new])]
        tallies = {floor: {seen: Tally() for seen in steps} for floor in floors}
        for _ in range(draws):
            prior = ruled_prior(self.entries, rule)
            for role, tasks in self.roles.items():
                if role != self.new:
                    self.teach(prior, role, tasks)
            mixed = rng.sample(self.roles[self.new], len(self.roles[self.new]))
            for before, seen in zip((0, *steps), steps, strict=False):
                self.teach(prior, self.new, mixed[before:seen])
                for floor in floors:
                    played = self.results[self.choose(prior, self.new, floor)]
                    tallies[floor][seen].add([played[task] for task in mixed[seen:]])
        return {
            floor_name(floor): {f"after_{seen}": t.as_dict() for seen, t in by_seen.items()}
            for floor, by_seen in tallies.items()
        }

    def alone(self, model: str) -> dict[str, Any]:
        """What a model did on every task, and how its record on the new role reads by session,
        which is how often it solved the task, and by request, where long sessions weigh more."""
        played = self.results[model]
        everything = Tally()
        everything.add(list(played.values()))
        new = [played[task] for task in self.roles[self.new]]
        steps = sum(p.steps for p in new)
        return {
            **everything.as_dict(),
            "new_role_by_session": sum(p.passed for p in new) / len(new),
            "new_role_by_request": sum(p.steps for p in new if p.passed) / steps,
        }


def run_labels(
    catalog: Catalog,
    folder: Path,
    models: Sequence[str],
    known: Sequence[Task],
    new: Sequence[Task],
    *,
    draws: int = DRAWS,
    seed: int = 0,
    root: Path = Path("results"),
) -> dict[str, Any]:
    results = read_results(folder, models, [*known, *new])
    replay = Replay(catalog, results, known, new)
    run = Run("labels", root=root, seeds={"draws": seed}, settings={"models": list(models)})
    rules: list[dict[str, Any]] = [
        {
            "rule": rule_name(rule),
            **rule.model_dump(include={"count", "family_min", "family_certainty"}),
            "halves": replay.halves(rule, FLOORS, draws, seed),
            "new_role": replay.new_role(rule, FLOORS, draws, seed),
        }
        for rule in RULES
    ]
    run.raw(rules)
    metrics: dict[str, Any] = {
        "tasks": len(known) + len(new),
        "known_tasks": len(known),
        "known_roles": len(replay.roles) - 1,
        "new_tasks": len(new),
        "draws": draws,
        "models": {model: replay.alone(model) for model in models},
        "rules": rules,
        "now": rule_name(PriorConfig()),
    }
    summary = run.finish("simulated", metrics, environment_=environment())
    write_report(run.folder, summary)
    return summary
