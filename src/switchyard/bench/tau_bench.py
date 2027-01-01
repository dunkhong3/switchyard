"""Whether routing wins on agent work that we did not write, which is tau-bench's (M36, ADR 0051).

tau-bench has an agent serve a customer, whom another model plays, by the
policy of an airline, a shop or a phone company and with its tools, and code
checks afterwards what the agent did to the company's records. Its three
domains have a prompt and tools of their own, so to the router they are three
roles. The benchmark is a clone at a pinned commit with an environment of its
own, both git-ignored, and none of its tasks is copied here, so a task is
named by its domain and its place in the benchmark's own frozen list.

A run plays one part. In 'learn' each single model plays the first half of
every domain, all on one ledger, and each request is labelled through
`POST /v1/feedback` with the reward that the benchmark gave its conversation.
In 'test' the same models and the router play the other half, each on a
ledger of its own, where the router starts from a copy of the one it learned
on and gets no more labels. Both reports say which model the router serves in
each domain, because if that is one model in all three then routing has
nothing to win.

Nobody knows beforehand how much of this work any model can do, and under a
floor that none of them reached the router of `v1.2.0` served the one with
the highest estimate whatever it cost. So the app sets its floor beside the
model that its owner would call for everything, and asks for the cheapest
whose estimate is within a margin of that model's, which since M39 is what
the default floor comes down to by itself (ADR 0053). What the default floor
serves is reported too, with what it would have come to by the single models'
own runs.

A third part, 'default', plays both halves on a new install, which has every
model and the floor that `switchyard config init` gives it, an empty ledger
and trials turned on, and which is told how each conversation ended. The
model beside it is not paid for again, because its results on these tasks are
saved (M41, ADR 0055).

Each conversation is one call of the benchmark's own command, which reaches
its models through a door that holds the spend guard (`switchyard.bench.door`),
the agent on a line of its arm, and the customer and the judge, which are
pinned to one model each, on lines to a gateway that the router has no part
in. What the last two cost is counted apart from what the agent costs.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import math
import os
import random
import shutil
import signal
import sqlite3
import subprocess
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import httpx

from switchyard.bench import new_install
from switchyard.bench.agents import (
    APP,
    STEP_TASK,
    alone,
    any_paid,
    any_real,
    paired,
    verdict,
    with_app,
)
from switchyard.bench.cold_start import BLOCK
from switchyard.bench.door import Door, Line
from switchyard.bench.new_install import NEW
from switchyard.bench.publish import write_report
from switchyard.bench.runs import Run, environment, git_state
from switchyard.bench.teach import outcome_label
from switchyard.core.config import SwitchyardConfig
from switchyard.cost.catalog import Catalog, CatalogEntry
from switchyard.cost.money import usd_to_nusd
from switchyard.evals.inprocess import in_process
from switchyard.evals.runner import model_info
from switchyard.evals.spend import SpendGuard
from switchyard.evals.stats import wilson

Part = Literal["learn", "test", "default"]

EXPERIMENT = "tau-bench"
COMMIT = "9daa383b5fe51615248e320759c86a9e100ba5fa"  # pragma: allowlist secret
DOMAINS = ("airline", "retail", "telecom")
SINGLES = ("openai/gpt-6-luna", "anthropic/claude-haiku-5-5", "openai/gpt-6.1-terra")
ROUTED = "economy"
CUSTOMER = "openai/gpt-6-luna"
JUDGE = "openai/gpt-6.2-sol"
# How hard the customer and the judge think, which is what the benchmark asks of its own.
EFFORT = "low"
# The benchmark's frozen list has this many tasks in each domain, and each half has half of them.
FROZEN = 50
HALF = 25
SPLIT_SEED = 36
# The model that the app's floor stands beside, and how far under its estimate another model's may
# be. With 25 graded tasks of each domain, this margin lets a model solve one of them fewer.
BESIDE = "openai/gpt-6.1-terra"
MARGIN = 0.06
# The router wins when it solves at most one task fewer than the best single model for every so
# many that it plays, which is three of a whole half, and costs at least this share less.
TASKS_A_MISS = 25
SAVING = 0.25
# With the default config a new install passes when it costs no more than the model beside it and
# solves at most this share of all tasks fewer (ADR 0055).
MAY_LOSE = 0.05
# The benchmark plays a conversation that broke down again, three times at most, and so do we.
ATTEMPTS = 4
BROKE_DOWN = "infrastructure_error"
# No conversation should take this many seconds, so one that does has hung.
TIMEOUT_S = 1800.0
LEARNED = "learned"
OPENINGS = "openings.json"
ANSWERED = """
SELECT session_id, final_model, input_tokens, cached_input_tokens, output_tokens, total_ms, cost_nusd
FROM requests WHERE status = 'ok' AND session_id IS NOT NULL
"""

# The benchmark's command line can set every model but one, which is the judge of plain-language
# assertions, so Python runs this as it starts in each of the benchmark's processes.
START_UP = '''"""Give the benchmark's judge of plain-language assertions the model this run pins it to."""

import json
import os

from tau2.evaluator import evaluator_nl_assertions as judge

judge.DEFAULT_LLM_NL_ASSERTIONS = os.environ["SWITCHYARD_JUDGE"]
judge.DEFAULT_LLM_NL_ASSERTIONS_ARGS = json.loads(os.environ["SWITCHYARD_JUDGE_ARGS"])
'''


@dataclass(frozen=True)
class Item:
    """One task, by its domain, its place in the domain's frozen list and the benchmark's name."""

    domain: str
    position: int
    task: str

    @property
    def name(self) -> str:
        return f"{self.domain}-{self.position:02d}"


def halves(domain: str, seed: int = SPLIT_SEED) -> tuple[list[int], list[int]]:
    """The places in a domain's frozen list that teach the router, and those that test it."""
    order = random.Random(f"{seed}:{domain}").sample(range(FROZEN), FROZEN)
    return order[:HALF], order[HALF:]


def chosen(clone: Path, part: Part, each: int) -> list[Item]:
    """The first `each` tasks of every domain's half, a domain at a time in turn, so that a run
    which its money ends has played about as many of each. The default config plays both halves."""
    if part == "default":
        return [*chosen(clone, "learn", each), *chosen(clone, "test", each)]
    if not 0 < each <= HALF:
        raise ValueError(f"a half has {HALF} tasks of each domain, so {each} cannot be played")
    lists: list[list[Item]] = []
    for domain in DOMAINS:
        path = clone / "data" / "tau2" / "task_subsets" / f"{domain}_{FROZEN}.json"
        names = [str(t) for t in json.loads(path.read_text())["task_ids"]]
        if len(names) != FROZEN:
            raise ValueError(f"{path} lists {len(names)} tasks, not {FROZEN}")
        half = halves(domain)[0 if part == "learn" else 1]
        lists.append([Item(domain, at, names[at]) for at in half[:each]])
    return [item for turn in zip(*lists, strict=True) for item in turn]


def pinned_clone(clone: Path, commit: str) -> Path:
    """Where the benchmark is, or `ValueError` when it is not the pinned one, because its tasks and
    its grader decide what a number means."""
    state = git_state(clone)
    if state["sha"] != commit:
        raise ValueError(f"{clone} is at commit {state['sha']}, and this run needs {commit}")
    if state["dirty"]:
        raise ValueError(f"{clone} has changes of its own, so it is not the pinned benchmark")
    return clone.resolve()


def bare_environment(clone: Path, home: Path, door: Door, talk: str, judge: str) -> dict[str, str]:
    """Everything a process of the benchmark gets to know, which is nothing of ours.

    Our own environment holds the providers' keys, and two of the benchmark's
    libraries load the nearest `.env` file above their folder, which is ours
    when the clone is inside this repository. With either in reach, a call that
    named no address would go to a provider past the spend guard. So the only
    key is the door's, a call without an address of its own reaches a line that
    the door does not have, and the loading of files is turned off.
    """
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": str(home),
        "PYTHONPATH": str(home / "start"),
        "PYTHON_DOTENV_DISABLED": "1",
        "LITELLM_MODE": "PRODUCTION",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "TAU2_DATA_DIR": str(clone / "data"),
        "OPENAI_API_KEY": door.key,
        "OPENAI_BASE_URL": door.base("stray", talk),
        "OPENAI_API_BASE": door.base("stray", talk),
        "SWITCHYARD_JUDGE": f"openai/{judge}",
        "SWITCHYARD_JUDGE_ARGS": json.dumps({"api_base": door.base("judge", talk)}),
    }


def command(
    clone: Path, item: Item, out: Path, addresses: Mapping[str, str], *, customer: str, judge: str
) -> list[str]:
    """The benchmark's own command for one conversation, with the address each model is called at.
    It is told to play nothing again, because a conversation played again needs a new session."""

    def args(line: str) -> str:
        return json.dumps({"api_base": addresses[line]})

    return [
        str(clone / ".venv" / "bin" / "tau2"),
        *("run", "--benchmark", "text", "--language", "en"),
        *("--domain", item.domain, "--task-ids", item.task),
        *("--agent-llm", "openai/switchyard/auto", "--agent-llm-args", args("agent")),
        *("--user-llm", f"openai/{customer}", "--user-llm-args", args("customer")),
        "--communicate-judge",
        json.dumps({"model": f"openai/{judge}", "model_args": {"api_base": addresses["judge"]}}),
        *("--max-retries", "0", "--save-to", str(out)),
    ]


def ending(out: Path, item: Item) -> dict[str, Any]:
    """How the benchmark says a conversation ended, and whether the agent solved its task."""
    path = out / f"en-{item.domain}" / "results.json"
    if path.exists():
        for played in json.loads(path.read_text())["simulations"]:
            reward = (played.get("reward_info") or {}).get("reward")
            if reward is not None:
                return {"passed": float(reward) == 1.0, "ended": played["termination_reason"]}
    return {"passed": False, "ended": BROKE_DOWN}


def slug(arm: str) -> str:
    return arm.rpartition("/")[2]


def only(config: SwitchyardConfig, models: Sequence[str]) -> SwitchyardConfig:
    return config.model_copy(update={"models": [b for b in config.models if b.id in models]})


def gateway_of(
    config: SwitchyardConfig, arm: Mapping[str, Any]
) -> tuple[SwitchyardConfig, Mapping[str, Any], list[str]]:
    """The config of the gateway that an arm plays on, what each of its calls says there, and the
    models that may answer them."""
    if "alone" in arm:
        gateway, policy = alone(with_app(config, {}), arm["alone"])
        return gateway, {"policy": policy, "task": STEP_TASK}, [arm["alone"]]
    models = list(arm["models"])
    return with_app(only(config, models), dict(arm.get("app", {}))), arm["controls"], models


def on_ledger(config: SwitchyardConfig, folder: Path, earlier: Path | None) -> SwitchyardConfig:
    """The config on a ledger in `folder`, which is empty unless it starts from an earlier one."""
    if earlier is not None and not folder.exists():
        shutil.copytree(earlier, folder)
    folder.mkdir(parents=True, exist_ok=True)
    url = f"sqlite+aiosqlite:///{folder / 'ledger.db'}"
    return config.model_copy(update={"storage": config.storage.model_copy(update={"db_url": url})})


@dataclass
class Bench:
    """One run, with what every conversation of it needs."""

    config: SwitchyardConfig
    catalog: Catalog
    clone: Path
    run: Run
    door: Door
    customer: str
    judge: str
    parallel: int
    max_steps: int | None
    openings: dict[str, dict[str, Any]] = field(default_factory=lambda: dict[str, Any]())

    def paid(self, models: Sequence[str]) -> list[CatalogEntry]:
        infos = [model_info(self.config, self.catalog, m) for m in models]
        return [i.entry for i in infos if i.paid and i.entry is not None]

    async def converse(self, arm: str, item: Item, name: str) -> dict[str, Any]:
        """Have the benchmark play one conversation, and read how it ended."""
        talk = f"{slug(arm)}.{name}"
        out = (self.run.folder / "tau2" / slug(arm) / name).resolve()
        home = (self.run.folder / "home").resolve()
        addresses = {
            "agent": self.door.base(slug(arm), name),
            "customer": self.door.base("customer", talk),
            "judge": self.door.base("judge", talk),
        }
        argv = command(self.clone, item, out, addresses, customer=self.customer, judge=self.judge)
        if self.max_steps is not None:
            argv += ["--max-steps", str(self.max_steps)]
        log = home / "logs" / f"{talk}.txt"
        with log.open("wb") as written:
            process = await asyncio.create_subprocess_exec(
                *argv,
                env=bare_environment(self.clone, home, self.door, talk, self.judge),
                cwd=home,
                stdout=written,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                await asyncio.wait_for(process.wait(), TIMEOUT_S)
            except TimeoutError:
                return {"passed": False, "ended": "timeout"}
            finally:
                # The benchmark starts a worker, which has to go when its parent is stopped.
                if process.returncode is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    await process.wait()
        return ending(out, item)

    async def play(
        self, arm: str, items: Sequence[Item], client: httpx.AsyncClient, *, teach: bool
    ) -> list[dict[str, Any]]:
        """An arm's conversations, a few at a time, until all are played or the door shuts."""
        left, rows = deque(items), list[dict[str, Any]]()

        async def one(item: Item) -> None:
            names: list[str] = []
            end: dict[str, Any] = {}
            for attempt in range(1, ATTEMPTS + 1):
                names.append(item.name if attempt == 1 else f"{item.name}.{attempt}")
                end = await self.converse(arm, item, names[-1])
                if end["ended"] != BROKE_DOWN:
                    break
                if self.door.shut is not None:
                    return  # No money or no model, which is not how the task ended.
            agent = [self.door.tally(slug(arm), n) for n in names]
            talks = [f"{slug(arm)}.{n}" for n in names]
            row = {
                "task": item.name,
                "domain": item.domain,
                "position": item.position,
                **end,
                "attempts": len(names),
                "steps": agent[-1].calls,
                "models": dict(Counter(m for t in agent for m in t.models)),
                "input_tokens": sum(t.input_tokens for t in agent),
                "cached_input_tokens": sum(t.cached_input_tokens for t in agent),
                "output_tokens": sum(t.output_tokens for t in agent),
                "cut": sum(t.cut for t in agent),
                "seconds": sum(t.seconds for t in agent),
                "cost_usd": sum(t.cost_usd for t in agent),
                "customer_usd": sum(self.door.tally("customer", t).cost_usd for t in talks),
                "judge_usd": sum(self.door.tally("judge", t).cost_usd for t in talks),
                "refused": [why for t in agent for why in t.refused],
            }
            if teach:
                # A conversation that hung before its first call shows nothing of its domain.
                if agent[0].opening:
                    self.openings.setdefault(item.domain, agent[0].opening)
                for request in agent[-1].requests:
                    label = outcome_label(request, bool(row["passed"]))
                    (await client.post("/v1/feedback", json=label)).raise_for_status()
            self.run.raw([{"arm": arm, **row}])
            rows.append(row)

        async def worker() -> None:
            while left and self.door.shut is None:
                await one(left.popleft())

        async with asyncio.TaskGroup() as group:
            for _ in range(self.parallel):
                group.create_task(worker())
        return rows


def figures(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What some conversations came to, with the customer and the judge apart from the agent."""
    n, passed = len(rows), sum(bool(r["passed"]) for r in rows)
    rate = wilson(passed, n)
    cost = sum(float(r["cost_usd"]) for r in rows)
    served: Counter[str] = Counter()
    for row in rows:
        served.update(row["models"])
    inputs = sum(int(r["input_tokens"]) for r in rows)
    return {
        "tasks": n,
        "passed": passed,
        "success_rate": {"value": rate.estimate, "low": rate.low, "high": rate.high},
        "cost_usd": cost,
        "cost_per_task_usd": cost / n if n else None,
        "customer_usd": sum(float(r["customer_usd"]) for r in rows),
        "judge_usd": sum(float(r["judge_usd"]) for r in rows),
        "steps_per_task": sum(int(r["steps"]) for r in rows) / n if n else None,
        "seconds_per_task": sum(float(r["seconds"]) for r in rows) / n if n else None,
        "cache_hit_rate": sum(int(r["cached_input_tokens"]) for r in rows) / inputs
        if inputs
        else 0.0,
        "played_again": sum(int(r["attempts"]) - 1 for r in rows),
        "endings": dict(sorted(Counter(str(r["ended"]) for r in rows).items())),
        "answers_cut": sum(int(r["cut"]) for r in rows),
        "steps_by_model": dict(sorted(served.items())),
    }


def arm_figures(arm: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "arm": arm,
        **figures(rows),
        "domains": [
            {"domain": d, **figures([r for r in rows if r["domain"] == d])} for d in DOMAINS
        ],
    }


def by_split(
    rows: Mapping[str, Sequence[Mapping[str, Any]]], split: Mapping[str, str]
) -> dict[str, Any]:
    """What it comes to when each domain has the model that `split` gives it, by the runs that the
    models played alone."""
    taken = [r for domain, model in split.items() for r in rows[model] if r["domain"] == domain]
    return {
        "models": dict(split),
        "passed": sum(bool(r["passed"]) for r in taken),
        "cost_usd": sum(float(r["cost_usd"]) for r in taken),
    }


def best_split(
    rows: Mapping[str, Sequence[Mapping[str, Any]]], singles: Sequence[str], fewer: int
) -> dict[str, Any]:
    """The cheapest way to give each domain a model that solves at most `fewer` tasks fewer than
    the best single model, picked with hindsight, which is the most a router could have won."""
    bar = max(sum(bool(r["passed"]) for r in rows[m]) for m in singles) - fewer
    every = [
        by_split(rows, dict(zip(DOMAINS, given, strict=True)))
        for given in itertools.product(singles, repeat=len(DOMAINS))
    ]
    able = [s for s in every if s["passed"] >= bar]
    return min(able, key=lambda s: (s["cost_usd"], -s["passed"]))


async def choices(
    config: SwitchyardConfig,
    catalog: Catalog,
    openings: Mapping[str, Mapping[str, Any]],
    controls: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """The model that the router serves in each domain by what its ledger says, under the app's
    floor and under the default one, asked for with dry runs of the first request of a
    conversation, which call no model."""

    async def ask(client: httpx.AsyncClient, domain: str, how: Mapping[str, Any]) -> Any:
        body = {
            **openings[domain],
            "model": "switchyard/auto",
            "switchyard": {**how, "dry_run": True},
        }
        headers = {"x-switchyard-app": APP}
        resp = await client.post("/v1/chat/completions", json=body, headers=headers)
        return resp.raise_for_status().json()["switchyard"]

    found: list[dict[str, Any]] = []
    async with in_process(config, catalog, dict(os.environ)) as client:
        for domain in (d for d in DOMAINS if d in openings):
            said = await ask(client, domain, controls)
            plain = await ask(client, domain, {"policy": ROUTED, "task": STEP_TASK})
            found.append(
                {
                    "domain": domain,
                    "serves": said["targets"][0]["model"],
                    "floor": said["decision"]["floor"]["value"],
                    "why": said["decision"]["reasons"],
                    "default_serves": plain["targets"][0]["model"],
                    "default_floor": plain["decision"]["floor"]["value"],
                    "default_why": plain["decision"]["reasons"],
                    "estimates": [
                        {k: c.get(k) for k in ("model", "q", "q_lcb", "cost_usd")}
                        for c in said["decision"]["candidates"]
                    ],
                }
            )
    return found


def finished(folder: Path, settings: Mapping[str, str]) -> dict[str, list[dict[str, Any]]]:
    """The conversations that an earlier run finished, by arm, or `ValueError` when it had other
    settings than these, or code that no commit holds."""
    manifest: dict[str, Any] = json.loads((folder / "manifest.json").read_text())
    if manifest.get("experiment") != EXPERIMENT:
        raise ValueError(f"{folder} is not a run of {EXPERIMENT}")
    if manifest["git"].get("dirty") is not False:
        raise ValueError(f"{folder} ran on a tree with uncommitted changes")
    then: dict[str, Any] = manifest["settings"]
    if other := [k for k in settings if then[k] != settings[k]]:
        raise ValueError(f"{folder} ran with another {', '.join(other)}")
    rows: dict[str, list[dict[str, Any]]] = {}
    for line in (folder / "raw.jsonl").read_text().splitlines():
        row: dict[str, Any] = json.loads(line)
        rows.setdefault(str(row.pop("arm")), []).append({"from_run": manifest["run_id"], **row})
    return rows


def session_of(run_id: str, arm: str, row: Mapping[str, Any]) -> str:
    """The session of a conversation, which is that of its last attempt when it broke down."""
    again = f".{row['attempts']}" if row["attempts"] > 1 else ""
    return f"{row.get('from_run', run_id)}-{arm}:{row['task']}{again}"


def answered(
    ledger: Path, line: str, prefix: str = ""
) -> dict[str, dict[tuple[str, str], list[sqlite3.Row]]]:
    """The answered calls that a ledger has of one line of the door, by the task they were made
    for, and by the run and the name of their conversation, which its `prefix` stands before."""
    found: dict[str, dict[tuple[str, str], list[sqlite3.Row]]] = {}
    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        for call in conn.execute(ANSWERED):
            run_id, _, rest = str(call["session_id"]).partition("-")
            named, _, conversation = rest.rpartition(":")
            if named != line or not conversation.startswith(prefix):
                continue
            name = conversation.removeprefix(prefix)
            by_name = found.setdefault(name.partition(".")[0], {})
            by_name.setdefault((run_id, name), []).append(call)
    return found


def with_broken_off(
    rows: Sequence[dict[str, Any]], arm: str, run_id: str, agent: Path, others: Path
) -> list[dict[str, Any]]:
    """An arm's conversations, each with what it had cost before the end of a run broke it off.

    Such a conversation leaves no row, and the run that carries on plays it
    again from its start. The ledgers go along with every call, though, so
    whatever they have of a task under the ID of another run than the one its
    row is from was lost that way, and what every attempt cost counts (ADR
    0051). The raw rows stay as they are, so a run that carries on this one
    finds the same again.
    """
    lines = {
        "cost_usd": answered(agent, arm),
        "customer_usd": answered(others, "customer", f"{slug(arm)}."),
        "judge_usd": answered(others, "judge", f"{slug(arm)}."),
    }
    whole: list[dict[str, Any]] = []
    for row in rows:
        own = str(row.get("from_run", run_id))
        lost = {
            key: {at: calls for at, calls in line.get(row["task"], {}).items() if at[0] != own}
            for key, line in lines.items()
        }
        played = [call for calls in lost["cost_usd"].values() for call in calls]
        whole.append(
            {
                **row,
                "attempts": row["attempts"] + len(set[tuple[str, str]]().union(*lost.values())),
                "models": dict(Counter(row["models"]) + Counter(c["final_model"] for c in played)),
                **{
                    key: row[key] + sum(int(c[key]) for c in played)
                    for key in ("input_tokens", "cached_input_tokens", "output_tokens")
                },
                "seconds": row["seconds"] + sum(float(c["total_ms"]) for c in played) / 1000.0,
                **{
                    key: row[key]
                    + sum(int(c["cost_nusd"]) for calls in at.values() for c in calls) / 1e9
                    for key, at in lost.items()
                },
            }
        )
    return whole


async def run_tau_bench(
    config: SwitchyardConfig,
    catalog: Catalog,
    clone: Path,
    part: Part,
    *,
    each: int = HALF,
    parallel: int = 6,
    max_usd: float = 5.0,
    max_steps: int | None = None,
    learned: Path | None = None,
    saved: Sequence[Path] = (),
    resume: Path | None = None,
    root: Path = Path("results"),
    commit: str = COMMIT,
    singles: Sequence[str] = SINGLES,
    beside: str = BESIDE,
    customer: str = CUSTOMER,
    judge: str = JUDGE,
) -> dict[str, Any]:
    """Play one half of the split, or both with the default config, and report what each arm
    solved and what it cost."""
    clone = pinned_clone(clone, commit)
    enabled = {b.id for b in config.models if b.enabled}
    if lacking := [m for m in (*singles, customer, judge) if m not in enabled]:
        raise ValueError(f"{lacking[0]} is not an enabled model")
    if part == "test" and learned is None:
        raise ValueError("the test needs the folder of the run that taught the router")
    if part == "default" and not saved:
        raise ValueError(f"the default config needs the runs that have {beside}'s saved results")
    items = chosen(clone, part, each)
    wanted = [i.name for i in items]
    routed: dict[str, Any] = {
        "policy": ROUTED,
        "task": STEP_TASK,
        "reference_model": beside,
        "quality_margin": MARGIN,
    }
    arms: dict[str, dict[str, Any]] = {m: {"alone": m} for m in singles}
    if part == "test":
        arms[ROUTED] = {"models": list(singles), "controls": routed}
    elif part == "default":
        new = {"models": sorted(enabled), "app": {"explore": True}, "controls": {"task": STEP_TASK}}
        arms = {NEW: new, beside: {"alone": beside}}
    called = [*(arms[NEW]["models"] if NEW in arms else singles), customer, judge]
    settings = {
        "part": part,
        "arms": str(arms),
        "tasks": str(len(items)),
        "tau2": commit,
        "customer": customer,
        "judge": judge,
        "parallel": str(parallel),
        "max_usd": str(max_usd),
    }
    if any_paid(config, called):
        settings["paid"] = "true"
    if max_steps is not None:
        settings["max_steps"] = str(max_steps)
    same = {"part": part, "tau2": commit, "customer": customer, "judge": judge}
    if learned is not None:
        finished(learned, {**same, "part": "learn"})
        settings["learned"] = learned.name
    saved_rows: list[dict[str, Any]] = []
    if part == "default":
        any_part = {k: v for k, v in same.items() if k != "part"}
        found = [finished(folder, any_part).get(beside, []) for folder in saved]
        saved_rows = new_install.in_order(itertools.chain(*found), wanted, beside)
        settings["beside"] = ", ".join(folder.name for folder in saved)
    before = finished(resume, same) if resume is not None else {}
    if resume is not None:
        settings["resumed"] = resume.name
    run = Run(EXPERIMENT, root=root, settings=settings, seeds={"split": SPLIT_SEED})
    (run.folder / "home" / "start").mkdir(parents=True)
    (run.folder / "home" / "logs").mkdir()
    (run.folder / "home" / "start" / "sitecustomize.py").write_text(START_UP)

    env = dict(os.environ)
    guard = SpendGuard(env, usd_to_nusd(Decimal(repr(max_usd))), run_id=run.run_id)
    door = Door(guard)
    bench = Bench(config, catalog, clone, run, door, customer, judge, parallel, max_steps)
    for earlier in (learned, resume):
        if earlier is not None and (earlier / OPENINGS).exists():
            bench.openings.update(json.loads((earlier / OPENINGS).read_text()))
    results: dict[str, list[dict[str, Any]]] = {}

    def ledger(name: str) -> tuple[Path, Path | None]:
        """Where an arm's ledger is, and the one it starts from, if it does not start empty."""
        if resume is not None and (resume / "ledgers" / name).exists():
            return run.folder / "ledgers" / name, resume / "ledgers" / name
        starts = learned / "ledgers" / LEARNED if learned is not None and name == ROUTED else None
        return run.folder / "ledgers" / name, starts

    async def arm(name: str) -> None:
        gateway, controls, models = gateway_of(config, arms[name])
        kept = [r for r in before.get(name, []) if r["task"] in wanted]
        run.raw([{"arm": name, **r} for r in kept])
        done = {r["task"] for r in kept}
        left = [i for i in items if i.name not in done]
        played: list[dict[str, Any]] = []
        placed = on_ledger(gateway, *ledger(LEARNED if part == "learn" else slug(name)))
        if left and door.shut is None:
            async with in_process(placed, catalog, env) as client:
                door.lines[slug(name)] = Line(
                    client,
                    "switchyard/auto",
                    f"{run.run_id}-{name}",
                    APP,
                    controls=controls,
                    paid=bench.paid(models),
                )
                played = await bench.play(name, left, client, teach=part != "test")
        results[name] = sorted([*kept, *played], key=lambda r: wanted.index(r["task"]))
        if kept:
            run.notes.append(f"The arm {name} counts {len(kept)} tasks that {resume} had finished.")

    others = on_ledger(with_app(only(config, [customer, judge]), {}), *ledger("others"))
    async with in_process(others, catalog, env) as side, door.open():
        # The benchmark reads the judge's answer as JSON, so the judge may write nothing else.
        as_json = {"response_format": {"type": "json_object"}}
        for line, model, more in (("customer", customer, {}), ("judge", judge, as_json)):
            door.lines[line] = Line(
                side,
                model,
                f"{run.run_id}-{line}",
                APP,
                params={"reasoning_effort": EFFORT, **more},
                paid=bench.paid([model]),
            )
        if part == "learn":
            # They share the ledger the router learns from, so they go one after another.
            for name in arms:
                await arm(name)
        else:
            await asyncio.gather(*(arm(name) for name in arms if not saved_rows or name != beside))
    ledgers = run.folder / "ledgers"
    tried = new_install.trials(ledgers / slug(NEW)) if NEW in results else set[str]()
    for name, played in results.items():
        agent = ledgers / (LEARNED if part == "learn" else slug(name)) / "ledger.db"
        whole = with_broken_off(played, name, run.run_id, agent, ledgers / "others" / "ledger.db")
        if again := sum(r["attempts"] for r in whole) - sum(r["attempts"] for r in played):
            run.notes.append(
                f"The arm {name} played {again} of its conversations again, because the end of "
                "an earlier run had broken them off, and counts what every attempt cost."
            )
        # A trial is found by the session of the row itself, before the attempts of others count.
        sessions = [session_of(run.run_id, name, r) for r in played]
        results[name] = [{**r, "session": s} for r, s in zip(whole, sessions, strict=True)]
    if saved_rows:
        run.raw([{"arm": beside, **r} for r in saved_rows])
        results[beside] = [{**r, "session": session_of("", beside, r)} for r in saved_rows]
    rows = [{**arm_figures(name, results[name]), **arms[name]} for name in arms]
    metrics: dict[str, Any] = {
        "part": part,
        "tasks": len(items),
        "each": each,
        "customer": customer,
        "judge": judge,
        "arms": rows,
        "spent_usd": guard.run_spent_nusd / 1e9,
    }
    (run.folder / OPENINGS).write_text(json.dumps(bench.openings, sort_keys=True) + "\n")
    # Nothing is tried while it is asked what it serves, or a dry run might name a model on trial.
    asked = {**arms.get(NEW, {"models": singles, "controls": routed}), "app": {}}
    gateway, controls, _ = gateway_of(config, asked)
    taught = (learned if part == "test" else None) or run.folder
    knows = taught / "ledgers" / (slug(NEW) if part == "default" else LEARNED)
    asking = on_ledger(gateway, run.folder / "ledgers" / "choices", knows)
    metrics["choices"] = served = await choices(asking, catalog, bench.openings, controls)
    metrics["one_model"] = len(served) == len(DOMAINS) and len({c["serves"] for c in served}) == 1
    if part == "default":
        domain_of = {i.name: i.domain for i in items}
        for row in rows:
            row |= new_install.learning(results[row["arm"]], domain_of, tried, BLOCK)
        rows[0]["paired"] = paired(results, [beside]).get(NEW, {})
        about = new_install.saved_in(saved)
        rule = new_install.rule_of(gateway_of(config, arms[NEW])[0])
        metrics |= {"single": beside, "block": BLOCK, "rule": rule, "beside": about}
        new, single = rows
        may_lose = math.floor(MAY_LOSE * len(items))
        if won := new_install.judge(new, single, len(items), saving=0.0, fewer=may_lose):
            metrics["verdict"] = won
        run.notes.append(
            "The new install started from an empty ledger and was told how each conversation "
            f"ended. {beside} was not played again, and its results are those of {about['runs']}, "
            f"the last of which ended on {about['played_on']}."
        )
    else:
        fewer = len(items) // TASKS_A_MISS
        metrics["rule"] = {"beside": beside, "margin": MARGIN, "fewer": fewer, "saving": SAVING}
    if part == "test" and all(r["tasks"] == len(items) for r in rows):
        fewer = metrics["rule"]["fewer"]
        metrics["verdict"] = verdict(arms, rows, len(items), fewer=fewer, saving=SAVING)
        metrics["paired"] = paired(results, singles)[ROUTED]
        metrics["best_split"] = best_split(results, singles, fewer)
        plain = {c["domain"]: c["default_serves"] for c in served}
        metrics["default_floor"] = by_split(results, plain)
    if door.shut is not None:
        run.notes.append(f"The run ended early, because {door.shut}.")
        metrics["stopped"] = door.shut
    real = any_real(config, called)
    if not real:
        run.notes.append(
            "Every model here is a fake, so this checks the pipeline and measures nothing."
        )
    summary = run.finish("measured" if real else "dry_run", metrics, environment_=environment())
    write_report(run.folder, summary)
    return summary
