"""Experiments E6 and E7 on agent work, over AgentLoop and captured sessions (design section 15, M16).

E7 asks whether routing helps agents. It runs the AgentLoop tasks under
'always_frontier', which pins every step to the frontier model,
'always_cheap', which pins them to the cheapest model, so the routed arms sit
between the two ends of the cost-quality frontier,
'always_local_medium', which pins them to the local medium model, the
'balanced' and 'economy' policies, a cascade policy and 'escalation', which
routes with a base policy and moves a session in trouble to the strong
model and holds it there (design section 7.11), each with a lease of its own
whose closing summary the report keeps. 'finish_check' has the cheap model
play every session until a check finds that it is about to end one with
something left undone, and the strong model then keeps that session. An arm
named by a model's catalog ID
plays that model alone, through a policy of the type 'fixed' on a gateway
that has no other model, so its requests are stored with their task and
prompt family, which a pinned request's are not, and a label on them can
teach the router (ADR 0043). It reports the success rate, the cost per
success, steps, escalations, the sessions that moved to the strong model and
the time per task. It also names the model to beat, which is the cheapest
single model that solved nearly every task, and gives for each arm the tasks
it and that model, always-cheap or always-frontier solved differently, with
McNemar's exact test on those pairs, and where several models each played
alone it says whether each router won against the best of them. An arm whose
model or policy is not
configured is skipped with its reason, and `order` runs only the arms it
names, in its order, which is the order in which money is spent should a
run's budget run out. An arm that can reach no model ends there with the
tasks it finished, as one whose budget ran out does, because an outage is not
the model's failure. Each task is written down as it finishes, and `resume`
names a run that stopped early, whose finished tasks then count in this one
(`switchyard.bench.resume`), while an arm in `keep` counts only those and
plays nothing more.

E6 asks what caching and stickiness save in agent sessions. It replays the
same tasks under 'provider_caching', where the gateway adds no cache plans
and sessions never stick to a model, then adds the gateway's breakpoints and
cache keys, then stickiness, then compaction, and it reports the cost per
session and the share of input tokens served from cache for each, with the
change in success rate that compaction brings. 'no_cache_hints' is worked
out from the first arm by pricing its cached tokens as if nothing had been
cached, because a provider's automatic caching cannot be turned off.

Both can also replay the sessions that one of our apps ran and the gateway
captured, under the same arms and variants, which is how they measure our own
agents' traffic. A replayed step counts when it makes the same tool calls as
the answer the app's verifier accepted, so for captured traffic both report
an agreement rate in place of a success rate, and only counts, rates and
costs reach the summary, because the design publishes this part as
aggregates only. A run on fakes is a dry run, which checks every step of the
pipeline and measures nothing.
"""

from __future__ import annotations

import functools
import hashlib
import math
import os
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx

from switchyard.agentloop.runner import AgentLoop, TaskResult, summarize
from switchyard.agentloop.tasks import Task
from switchyard.bench import resume as resuming
from switchyard.bench.plots import e6_plot, e7_plot
from switchyard.bench.publish import write_report
from switchyard.bench.replay import Captured, Replay, Session
from switchyard.bench.runs import Run, environment
from switchyard.bench.teach import outcome_label
from switchyard.core.config import (
    EscalationConfig,
    FinishCheckConfig,
    PolicyConfig,
    SwitchyardConfig,
)
from switchyard.cost.catalog import Catalog
from switchyard.cost.money import usd_to_nusd
from switchyard.evals.inprocess import in_process
from switchyard.evals.spend import SpendGuard
from switchyard.evals.stats import mcnemar_exact
from switchyard.routing.virtual import all_policies

APP = "eval"
ARMS = (
    "always_frontier",
    "always_cheap",
    "always_local_medium",
    "balanced",
    "economy",
    "cascade",
    "escalation",
    "finish_check",
)
# The arms each AgentLoop arm is compared with, task by task, beside the model to beat.
PAIRED_WITH = ("always_cheap", "always_frontier")
# The arms that pin every step to one model, as an arm named by a model's ID does.
PINNED = ("always_cheap", "always_frontier", "always_local_medium")
# The share of a run's tasks a single model must solve before it can be the one to beat.
TO_BEAT = 0.95
# A router wins when it solves at most this many tasks fewer than the single model that solved
# the most and costs at least this share less than the best single model (ADR 0045).
FEWER = 2
SAVING = 0.25
# What each step of a session is, which every call says in a header, because the router
# files a session's first step under another task when nothing names it (section 7.3).
STEP_TASK = "tool_step"
# Fewer digits than a card number has, so nothing takes a reference for one.
REFERENCE_DIGITS = 12
E6_VARIANTS: dict[str, dict[str, Any]] = {
    "provider_caching": {
        "cache_plans": False,
        "switch_margin": -1.0,
        "allow_context_transform": False,
    },
    "breakpoints_and_keys": {
        "cache_plans": True,
        "switch_margin": -1.0,
        "allow_context_transform": False,
    },
    "stickiness": {"cache_plans": True, "switch_margin": 0.05, "allow_context_transform": False},
    "compaction": {"cache_plans": True, "switch_margin": 0.05, "allow_context_transform": True},
}


def reference(run_id: str) -> str:
    """The digits that open every prompt of an arm, which are its own, so that it never reads
    a prompt cache that another arm wrote. They are digits alone and always as many, because a
    prompt's family hashes its system prompt with the digits masked (section 7.2), so any
    other reference would give each arm families that no other arm's labels can reach."""
    number = int(hashlib.sha256(run_id.encode()).hexdigest(), 16) % 10**REFERENCE_DIGITS
    return f"{number:0{REFERENCE_DIGITS}d}"


def alone(
    config: SwitchyardConfig, model: str, beside: Collection[str] = ()
) -> tuple[SwitchyardConfig, str]:
    """A gateway's config that can call one model and no other, and the policy that names it.

    Models named `beside` it can be called too, but the policy never picks
    them, so only an escalation or a check reaches them. The policy has the
    model in its name, because the registry keeps the first version of a name
    live, so one name for every model would have each arm play the first one's.
    """
    policy = f"alone-{model}"
    changes: dict[str, Any] = {
        "models": [b for b in config.models if b.id == model or b.id in beside],
        "policies": {**config.policies, policy: PolicyConfig(type="fixed", model=model)},
    }
    return config.model_copy(update=changes), policy


def with_app(config: SwitchyardConfig, changes: dict[str, Any]) -> SwitchyardConfig:
    """The config an arm plays under, with the changes made to its app.

    Pacing is held still, because it reads the eval app's budget, which a
    paid run has to spend past its plan, and would raise the price of a
    dollar every minute until 'balanced' chose by cost alone.
    """
    apps = {name: dict(settings) for name, settings in config.apps.items()}
    apps[APP] = {
        **apps.get(APP, {}),
        "loop_guard": False,
        "limits": {"rpm": None, "tpm": None, "concurrent": None},
        "cache": {"exact": False, "semantic": False},
        **changes,
    }
    still = config.pacing.model_copy(update={"eta": 0.0})
    return config.model_copy(update={"apps": apps, "pacing": still})


def any_paid(config: SwitchyardConfig, models: list[str]) -> bool:
    """Whether any of the models costs money, which `make reproduce` leaves out."""
    for model in models:
        for binding in config.bindings_for(model):
            provider = config.provider(binding.provider)
            if provider is not None and provider.paid:
                return True
    return False


def any_real(config: SwitchyardConfig, models: list[str]) -> bool:
    """Whether any of the models is served by something other than a fake."""
    for model in models:
        for binding in config.bindings_for(model):
            provider = config.provider(binding.provider)
            if provider is not None and (provider.kind != "fake" or provider.simulate_paid):
                return True
    return False


@dataclass
class RecordedLoop(AgentLoop):
    """AgentLoop that hands over each task's result as soon as it has one, because a run that
    is killed partway would otherwise lose tasks it has already paid for.

    With `report` it is also an app that tells the gateway how each session
    ended before it starts the next one, so the router learns as it goes.
    """

    keep: Callable[[dict[str, Any]], None] | None = None
    report: bool = False
    _answered: list[str] = field(default_factory=lambda: list[str](), init=False)

    async def _post(self, path: str, body: dict[str, Any]) -> httpx.Response:
        resp = await super()._post(path, body)
        if path == "/v1/chat/completions" and resp.status_code == 200:
            self._answered.append(resp.headers["x-switchyard-request-id"])
        return resp

    async def run_task(self, task: Task, lease: str) -> TaskResult:
        self._answered.clear()
        result = await super().run_task(task, lease)
        if self.report:
            for request in self._answered:
                label = outcome_label(request, result.passed)
                (await self.client.post("/v1/feedback", json=label)).raise_for_status()
        if self.keep is not None:
            self.keep(asdict(result))
        return result


async def play_arm(
    config: SwitchyardConfig,
    catalog: Catalog,
    tasks: list[Task],
    *,
    model: str,
    policy: str | None,
    run_id: str,
    max_usd: float,
    lease_usd: float,
    sessions: list[Session] | None = None,
    keep: Callable[[dict[str, Any]], None] | None = None,
    report: bool = False,
) -> dict[str, Any]:
    """One arm over AgentLoop's tasks, or over captured sessions when it is given them."""
    env = dict(os.environ)
    guard = SpendGuard(env, run_cap_nusd=usd_to_nusd(Decimal(repr(max_usd))), run_id=run_id)
    async with in_process(config, catalog, env) as client:
        # Every arm replays the same requests, so each opens its prompts with its own
        # reference, or a later arm would read the prompt caches an earlier one wrote.
        opening = reference(run_id)
        if sessions is not None:
            replay = Replay(
                client, config, catalog, model, run_id, policy, guard, lease_usd, salt=opening
            )
            return await replay.replay(sessions)
        loop = RecordedLoop(
            client,
            config,
            catalog,
            model,
            run_id,
            policy,
            guard,
            lease_usd,
            headers={"x-switchyard-task": STEP_TASK},
            salt=opening,
            keep=keep,
            report=report,
        )
        return await loop.run(tasks)


def e7_arms(
    config: SwitchyardConfig,
    *,
    frontier: str | None,
    local_medium: str | None,
    cascade: str | None,
    cheap: str | None = None,
    escalate: str | None = None,
    escalation: dict[str, Any] | None = None,
    base: str = "economy",
    finish: FinishCheckConfig | None = None,
    order: list[str] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """The arms E7 can run on this config, and the reason each other arm cannot.

    The escalation arm routes with `base` and moves a session in trouble to
    `escalate`, with the thresholds in `escalation` over the defaults, all of
    which its settings record, and the cascade's `trouble` verifier reads the
    same thresholds. The finish check's arm turns every one of those signs off,
    so only the check `finish` moves a session of `cheap` to `escalate`. With `order`, only the arms it names run, in its order,
    and there a model's catalog ID names an arm that plays that model alone.
    """
    enabled = {b.id for b in config.models if b.enabled}
    policies = all_policies(config.policies)
    arms: dict[str, dict[str, Any]] = {}
    skipped: dict[str, str] = {}
    pinned = (("always_frontier", frontier), ("always_cheap", cheap))
    for name, model in (*pinned, ("always_local_medium", local_medium)):
        if model and model in enabled:
            arms[name] = {"model": model, "policy": None}
        else:
            skipped[name] = f"{model} is not an enabled model" if model else "no model was named"
    arms["balanced"] = {"model": "switchyard/auto", "policy": "balanced"}
    arms["economy"] = {"model": "switchyard/auto", "policy": "economy"}
    if cascade and cascade in policies and policies[cascade].type == "cascade":
        arms["cascade"] = {"model": "switchyard/auto", "policy": cascade}
        if escalation:
            # The cascade's trouble verifier reads the same thresholds as the escalation arm,
            # though its sessions never move, so the two are tightened the same way.
            same = EscalationConfig(**{**escalation, "enabled": False})
            arms["cascade"]["app"] = {"escalation": same.model_dump()}
    else:
        skipped["cascade"] = f"{cascade or 'no policy'} is not a cascade policy in the config"
    if escalate and escalate in enabled:
        settings = EscalationConfig(**{**(escalation or {}), "enabled": True, "model": escalate})
        arms["escalation"] = {
            "model": "switchyard/auto",
            "policy": base,
            "app": {"escalation": settings.model_dump()},
        }
    else:
        why = f"{escalate} is not an enabled model" if escalate else "no strong model was named"
        skipped["escalation"] = why
    if finish is None or not cheap or not escalate:
        skipped["finish_check"] = "it needs a check, a cheap model and a strong model"
    elif lacking := [m for m in (cheap, escalate, finish.model) if m not in enabled]:
        skipped["finish_check"] = f"{lacking[0]} is not an enabled model"
    else:
        only = EscalationConfig(
            enabled=True,
            model=escalate,
            tool_errors=None,
            invalid_calls=None,
            repeated_calls=None,
            retries=None,
            steps_factor=None,
            finish_check=finish,
        )
        beside = [escalate, finish.model]
        arms["finish_check"] = {
            "model": "switchyard/auto",
            "policy": alone(config, cheap, beside)[1],
            "first": cheap,
            "beside": beside,
            "app": {"escalation": only.model_dump()},
        }
    if order is not None:
        unknown = [name for name in order if name not in ARMS and name not in enabled]
        if unknown:
            raise ValueError(f"E7 has no arm {', '.join(unknown)}")
        for model in [name for name in order if name in enabled]:
            _, policy = alone(config, model)
            arms[model] = {"model": "switchyard/auto", "policy": policy, "alone": model}
        for name in [n for n in arms if n not in order]:
            del arms[name]
            skipped[name] = "the run did not ask for it"
        arms = {name: arms[name] for name in order if name in arms}
    return arms, skipped


def single_model(name: str, arm: Mapping[str, Any]) -> str | None:
    """The one model that played every step of an arm, or None when a router chose."""
    if "alone" in arm:
        return str(arm["alone"])
    return str(arm["model"]) if name in PINNED else None


def to_beat(
    arms: Mapping[str, Mapping[str, Any]], rows: Sequence[Mapping[str, Any]], tasks: int
) -> dict[str, Any] | None:
    """The cheapest single model that solved nearly every task of the run, which is what routing
    has to beat, because anyone could call that model for everything instead. A model that did
    not play every task cannot be it, since what it would do on the rest is not known."""
    bar = math.ceil(TO_BEAT * tasks)
    able = [
        (float(row["cost_usd"]), str(row["arm"]), model)
        for row in rows
        if (model := single_model(str(row["arm"]), arms[str(row["arm"])])) is not None
        and row["tasks"] == tasks
        and row["passed"] >= bar
    ]
    if not able:
        return None
    _, arm, model = min(able)
    return {"arm": arm, "model": model, "bar": bar}


def verdict(
    arms: Mapping[str, Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    tasks: int,
    *,
    fewer: int = FEWER,
    saving: float = SAVING,
) -> dict[str, Any] | None:
    """Whether each arm that routes beat the best single model, by a rule that was written down
    before the test it was made for (ADR 0045).

    The best single model is the cheapest of those that solved at most `fewer`
    tasks fewer than the one that solved the most, because whoever picks one
    model for everything may make the same allowance as the router. An arm that
    did not play every task is left out, and with a single model or none beside
    the router there is nothing to say.
    """
    whole = [r for r in rows if r["tasks"] == tasks]
    model = {str(r["arm"]): single_model(str(r["arm"]), arms[str(r["arm"])]) for r in whole}
    single = [r for r in whole if model[str(r["arm"])] is not None]
    routed = [r for r in whole if model[str(r["arm"])] is None]
    if len(single) < 2 or not routed:
        return None
    bar = max(int(r["passed"]) for r in single) - fewer
    able = [(float(r["cost_usd"]), str(r["arm"])) for r in single if r["passed"] >= bar]
    cost, best = min(able)
    return {
        "bar": bar,
        "fewer": fewer,
        "saving": saving,
        "arm": best,
        "model": model[best],
        "routed": [
            {
                "arm": r["arm"],
                "passed": r["passed"],
                "saved": 1.0 - float(r["cost_usd"]) / cost if cost else None,
                "won": bool(
                    r["passed"] >= bar and float(r["cost_usd"]) <= (1.0 - saving) * cost and cost
                ),
            }
            for r in routed
        ],
    }


def paired(
    results: dict[str, list[dict[str, Any]]], others: Sequence[str] = PAIRED_WITH
) -> dict[str, dict[str, Any]]:
    """For each arm, how it and each of the `others` it is compared with fared on the tasks
    both ran, which are always-cheap and always-frontier unless the caller adds one.

    `this_only` counts the tasks the arm solved and the other did not, and
    `other_only` the reverse, and `p` is McNemar's exact two-sided test that
    the two are equally often right on the same tasks. What each spent on
    those tasks stands beside what each solved, because an arm that its
    budget stopped early played only the first of them.
    """
    passed = {arm: {r["task"]: bool(r["passed"]) for r in rows} for arm, rows in results.items()}
    cost = {arm: {r["task"]: float(r["cost_usd"]) for r in rows} for arm, rows in results.items()}
    out: dict[str, dict[str, Any]] = {}
    for arm, mine in passed.items():
        for other in dict.fromkeys(others):
            if other == arm or other not in passed:
                continue
            common = sorted(set(mine) & set(passed[other]))
            if not common:
                continue
            a = [mine[t] for t in common]
            b = [passed[other][t] for t in common]
            out.setdefault(arm, {})[other] = {
                "tasks": len(common),
                "this_passed": sum(a),
                "other_passed": sum(b),
                "this_only": sum(x and not y for x, y in zip(a, b, strict=True)),
                "other_only": sum(y and not x for x, y in zip(a, b, strict=True)),
                "p": mcnemar_exact(a, b),
                "this_cost_usd": sum(cost[arm][t] for t in common),
                "other_cost_usd": sum(cost[other][t] for t in common),
            }
    return out


def task_results(rows: list[dict[str, Any]]) -> list[TaskResult]:
    """Raw rows as the results AgentLoop gave, without what a run adds, such as its arm."""
    known = {f.name for f in fields(TaskResult)}
    return [TaskResult(**{k: v for k, v in row.items() if k in known}) for row in rows]


def steps_by_model(rows: list[dict[str, Any]]) -> dict[str, int]:
    """How many of an arm's steps each model answered."""
    return dict(sorted(Counter(m for row in rows for m in row["models"] if m).items()))


def arm_row(arm: str, results: list[dict[str, Any]], stopped: str | None = None) -> dict[str, Any]:
    """What an arm's tasks came to, in all and on each level, and why it stopped, if it did."""
    row: dict[str, Any] = {"arm": arm, **summarize(task_results(results))}
    if stopped is not None:
        row["stopped"] = stopped
    row["steps_by_model"] = steps_by_model(results)
    for level, found in row["by_level"].items():
        # A router may do well on one tier and badly on another, which a total hides.
        group = [r for r in results if str(r["level"]) == level]
        found["cost_usd"] = sum(float(r["cost_usd"]) for r in group)
        found["steps_by_model"] = steps_by_model(group)
    return row


def _callable(config: SwitchyardConfig, arms: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Every model that some arm could call, which for a routed arm is every enabled one."""
    single = [single_model(name, arm) for name, arm in arms.items()]
    routed = [b.id for b in config.models if b.enabled] if None in single else []
    return [*(m for m in single if m is not None), *routed]


async def run_e7(
    config: SwitchyardConfig,
    catalog: Catalog,
    tasks: list[Task],
    *,
    root: Path = Path("results"),
    frontier: str | None = None,
    local_medium: str | None = None,
    cascade: str | None = None,
    max_usd: float = 5.0,
    lease_usd: float | None = None,
    captured: Captured | None = None,
    cheap: str | None = None,
    escalate: str | None = None,
    escalation: dict[str, Any] | None = None,
    base: str = "economy",
    finish: FinishCheckConfig | None = None,
    order: list[str] | None = None,
    resume: Path | None = None,
    keep: Collection[str] = (),
) -> dict[str, Any]:
    if not tasks and captured is None:
        raise ValueError("E7 needs AgentLoop tasks, captured sessions or both")
    if resume is not None and captured is not None:
        raise ValueError("only a run over AgentLoop's tasks can be resumed")
    if keep and resume is None:
        raise ValueError("an arm can keep its tasks only from a run that this one resumes")
    arms, skipped = e7_arms(
        config,
        frontier=frontier,
        local_medium=local_medium,
        cascade=cascade,
        cheap=cheap,
        escalate=escalate,
        escalation=escalation,
        base=base,
        finish=finish,
        order=order,
    )
    if absent := [name for name in keep if name not in arms]:
        raise ValueError(f"the run has no arm {', '.join(absent)} to keep")
    used = _callable(config, arms)
    settings = _settings(arms, tasks, captured, max_usd)
    if keep:
        settings["kept_only"] = ", ".join(sorted(keep))
    if any_paid(config, used):
        settings["paid"] = "true"
    earlier = resuming.load(resume, arms) if resume is not None else None
    if earlier is not None:
        settings["resumed"] = earlier.described()
    run = Run("e7", root=root, settings=settings)
    if earlier is not None:
        run.notes += earlier.cut_note(arms)
    rows: list[dict[str, Any]] = []
    replayed: list[dict[str, Any]] = []
    solved: dict[str, list[dict[str, Any]]] = {}
    for name, arm in arms.items():
        gateway = with_app(config, arm.get("app", {}))
        if "alone" in arm:
            gateway, _ = alone(gateway, arm["alone"])
        if "first" in arm:
            gateway, _ = alone(gateway, arm["first"], arm["beside"])
        play = functools.partial(
            play_arm,
            gateway,
            catalog,
            model=arm["model"],
            policy=arm["policy"],
            max_usd=max_usd,
            # Each arm's lease is as large as its own cap unless the run names one, because a
            # smaller lease would refuse the arm's last tasks before its cap was reached.
            lease_usd=lease_usd if lease_usd is not None else max_usd,
        )
        if tasks:
            wanted = [t.id for t in tasks]
            only_kept = name in keep
            kept = earlier.kept(name, wanted, whole=only_kept) if earlier is not None else []
            if kept:
                run.raw(kept)
            done = {str(r["task"]) for r in kept}
            left = [] if only_kept else [t for t in tasks if t.id not in done]
            report: dict[str, Any] = {"metrics": {}, "results": [], "lease": {}}
            if left:
                report = await play(
                    left,
                    run_id=f"{run.run_id}-{name}",
                    keep=functools.partial(write_task, run, name),
                )
            results = sorted([*kept, *report["results"]], key=lambda r: wanted.index(r["task"]))
            row = arm_row(name, results, report["metrics"].get("stopped"))
            # The lease is this run's own, so it covers only the tasks this run played.
            row["lease"] = report["lease"]
            if earlier is not None and kept:
                row["kept"] = {"tasks": len(kept), "only": only_kept, "runs": earlier.runs(kept)}
                run.notes.append(earlier.note(name, kept, played=len(left), whole=only_kept))
            rows.append(row)
            solved[name] = results
            whole = {"metrics": row, "results": results}
            run.notes += stopped_note(f"The arm {name}", whole, len(tasks), "tasks")
        if captured is not None:
            run_id = f"{run.run_id}-{name}-captured"
            report = await play([], run_id=run_id, sessions=captured.sessions)
            run.raw([{"arm": name, "captured": captured.app, **r} for r in report["results"]])
            replayed.append({"arm": name, **report["metrics"], "lease": report["lease"]})
            run.notes += stopped_note(f"The arm {name}", report, len(captured.sessions), "sessions")
    status = "measured" if any_real(config, used) else "dry_run"
    if tasks:
        run.notes.append(
            f"AgentLoop's {len(tasks)} tasks ran with a lease for each arm, every step named its "
            f"task, {STEP_TASK}, and every arm opened its prompts with digits of its own."
        )
    if captured is not None:
        run.notes.append(captured.note())
    run.notes += [f"The arm {name} was skipped, because {why}." for name, why in skipped.items()]
    if status == "dry_run":
        run.notes.append(
            "Every model here is a fake, so this checks the pipeline and measures nothing."
        )
    metrics: dict[str, Any] = {"arms": rows, "skipped": skipped, "tasks": len(tasks)}
    beat = to_beat(arms, rows, len(tasks)) if rows else None
    if beat is not None:
        metrics["to_beat"] = beat
    judged = verdict(arms, rows, len(tasks)) if rows else None
    if judged is not None:
        metrics["verdict"] = judged
    rivals = [found["arm"] for found in (beat, judged) if found is not None]
    compared = paired(solved, [*PAIRED_WITH, *rivals])
    for row in rows:
        if model := single_model(row["arm"], arms[row["arm"]]):
            row["alone"] = model
        if row["arm"] in compared:
            row["paired"] = compared[row["arm"]]
    if rows:
        e7_plot(metrics, run.folder / "success_vs_cost.png")
    if captured is not None:
        metrics["captured"] = {**_described(captured), "arms": replayed}
        e7_plot(
            {"arms": replayed},
            run.folder / "agreement_vs_cost.png",
            rate="agreement_rate",
            cost="cost_per_agreement_usd",
            labels=("cost per agreeing step (USD)", "agreement with accepted answers"),
        )
    summary = run.finish(status, metrics, environment_=environment())
    write_report(run.folder, summary)
    return summary


def write_task(run: Run, arm: str, result: dict[str, Any]) -> None:
    run.raw([{"arm": arm, **result}])


def _settings(
    arms: dict[str, Any], tasks: list[Task], captured: Captured | None, max_usd: float
) -> dict[str, str]:
    return {
        "arms": str(arms),
        "tasks": str(len(tasks)),
        "captured": captured.app if captured else "",
        "sessions": str(len(captured.sessions)) if captured else "0",
        "max_usd": str(max_usd),
    }


def _described(captured: Captured) -> dict[str, Any]:
    """What a summary says about captured sessions, which is counts and never their content."""
    return {
        "app": captured.app,
        "sessions": len(captured.sessions),
        "steps": captured.steps,
        "scored": captured.scored,
    }


def _uncached_cost(report: dict[str, Any], catalog: Catalog) -> float:
    """What a run would have cost with its cached tokens priced like any other input."""
    extra = 0.0
    for result in report["results"]:
        model = next((m for m in result["models"] if m), None)
        if model is None or model not in catalog:
            continue
        price = catalog.get(model).price  # type: ignore[union-attr]
        per_token = float(price.input_per_mtok or 0) / 1e6
        read = float(catalog.get(model).cache.read_multiplier or 1.0)  # type: ignore[union-attr]
        extra += result["cached_input_tokens"] * per_token * (1.0 - read)
    return float(report["metrics"]["cost_usd"]) + extra


def _variant_rows(
    reports: dict[str, dict[str, Any]], catalog: Catalog, sessions: int, rate: str
) -> list[dict[str, Any]]:
    """One row for each caching variant, after a 'no_cache_hints' row worked out from the first."""
    rows: list[dict[str, Any]] = [
        {
            "variant": name,
            "cost_per_session_usd": report["metrics"]["cost_usd"] / max(sessions, 1),
            "cache_hit_rate": report["metrics"]["cache_hit_rate"],
            rate: report["metrics"][rate],
            "seconds": report["metrics"]["seconds"],
            "lease": report["lease"],
        }
        for name, report in reports.items()
    ]
    first = reports["provider_caching"]
    rows.insert(
        0,
        {
            "variant": "no_cache_hints",
            "cost_per_session_usd": _uncached_cost(first, catalog) / max(sessions, 1),
            "cache_hit_rate": 0.0,
            rate: rows[0][rate],
            "worked_out": "from provider_caching, with cached tokens priced as uncached",
        },
    )
    return rows


def stopped_note(who: str, report: dict[str, Any], total: int, what: str) -> list[str]:
    """A note for an arm or variant that ended before its last item, with what ended it."""
    why = report["metrics"].get("stopped")
    if why is None:
        return []
    return [f"{who} stopped after {len(report['results'])} of its {total} {what}, because {why}."]


def _compaction_change(rows: list[dict[str, Any]], rate: str) -> float:
    by_name = {r["variant"]: r for r in rows}
    return float(by_name["compaction"][rate]["value"] - by_name["stickiness"][rate]["value"])


async def run_e6(
    config: SwitchyardConfig,
    catalog: Catalog,
    tasks: list[Task],
    *,
    root: Path = Path("results"),
    model: str = "switchyard/auto",
    max_usd: float = 5.0,
    lease_usd: float | None = None,
    captured: Captured | None = None,
) -> dict[str, Any]:
    if not tasks and captured is None:
        raise ValueError("E6 needs AgentLoop tasks, captured sessions or both")
    settings = {
        "model": model,
        "tasks": str(len(tasks)),
        "captured": captured.app if captured else "",
        "sessions": str(len(captured.sessions)) if captured else "0",
    }
    enabled = [b.id for b in config.models if b.enabled]
    if any_paid(config, enabled if model.startswith("switchyard/") else [model]):
        settings["paid"] = "true"
    run = Run("e6", root=root, settings=settings)
    loops: dict[str, dict[str, Any]] = {}
    replays: dict[str, dict[str, Any]] = {}
    for name, changes in E6_VARIANTS.items():
        changed = with_app(config, changes)
        lease = lease_usd if lease_usd is not None else max_usd
        play = functools.partial(
            play_arm, changed, catalog, model=model, policy=None, max_usd=max_usd, lease_usd=lease
        )
        if tasks:
            report = await play(tasks, run_id=f"{run.run_id}-{name}")
            run.raw([{"variant": name, **r} for r in report["results"]])
            loops[name] = report
            run.notes += stopped_note(f"The variant {name}", report, len(tasks), "tasks")
        if captured is not None:
            run_id = f"{run.run_id}-{name}-captured"
            report = await play([], run_id=run_id, sessions=captured.sessions)
            run.raw([{"variant": name, "captured": captured.app, **r} for r in report["results"]])
            replays[name] = report
            run.notes += stopped_note(
                f"The variant {name}", report, len(captured.sessions), "sessions"
            )
    out: dict[str, Any] = {"tasks": len(tasks)}
    if loops:
        rows = _variant_rows(loops, catalog, len(tasks), "success_rate")
        out["variants"] = rows
        out["compaction_success_change"] = _compaction_change(rows, "success_rate")
        e6_plot(out, run.folder / "cost_waterfall.png")
    if captured is not None:
        rows = _variant_rows(replays, catalog, len(captured.sessions), "agreement_rate")
        out["captured"] = {
            **_described(captured),
            "variants": rows,
            "compaction_agreement_change": _compaction_change(rows, "agreement_rate"),
        }
        e6_plot({"variants": rows}, run.folder / "cost_waterfall_captured.png")
    status = (
        "measured" if any_real(config, [b.id for b in config.models if b.enabled]) else "dry_run"
    )
    if tasks:
        run.notes.append(f"AgentLoop's {len(tasks)} sessions were replayed under each variant.")
    if captured is not None:
        run.notes.append(captured.note())
    if status == "dry_run":
        run.notes.append(
            "Every model here is a fake, whose prefix cache ignores cache plans, so this checks the pipeline and measures nothing."
        )
    summary = run.finish(status, out, environment_=environment())
    write_report(run.folder, summary)
    return summary
