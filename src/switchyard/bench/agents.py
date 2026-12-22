"""Experiments E6 and E7 on agent work, over AgentLoop and captured sessions (design section 15, M16).

E7 asks whether routing helps agents. It runs the AgentLoop tasks under
'always_frontier', which pins every step to the frontier model,
'always_cheap', which pins them to the cheapest model, so the routed arms sit
between the two ends of the cost-quality frontier,
'always_local_medium', which pins them to the local medium model, the
'balanced' and 'economy' policies, a cascade policy and 'escalation', which
routes with a base policy and moves a session in trouble to the strong
model and holds it there (design section 7.11), each with a lease of its own
whose closing summary the report keeps. It reports the success rate, the
cost per success, steps, escalations, the sessions that moved to the strong
model and the time per task, and for each arm the tasks it and always-cheap
or always-frontier solved differently, with McNemar's exact test on those
pairs. An arm whose model or policy is not configured is skipped with its
reason, and `order` runs only the arms it names, in its order, which is the
order in which money is spent should a run's budget run out. Each task is
written down as it finishes, and `resume` names a run that stopped early,
whose finished tasks then count in this one (`switchyard.bench.resume`).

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
import os
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from decimal import Decimal
from pathlib import Path
from typing import Any

from switchyard.agentloop.runner import AgentLoop, TaskResult, summarize
from switchyard.agentloop.tasks import Task
from switchyard.bench import resume as resuming
from switchyard.bench.plots import e6_plot, e7_plot
from switchyard.bench.publish import write_report
from switchyard.bench.replay import Captured, Replay, Session
from switchyard.bench.runs import Run, environment
from switchyard.core.config import EscalationConfig, SwitchyardConfig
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
)
# The arms each AgentLoop arm is compared with, task by task.
PAIRED_WITH = ("always_cheap", "always_frontier")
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


def _with_app(config: SwitchyardConfig, changes: dict[str, Any]) -> SwitchyardConfig:
    apps = {name: dict(settings) for name, settings in config.apps.items()}
    apps[APP] = {
        **apps.get(APP, {}),
        "loop_guard": False,
        "limits": {"rpm": None, "tpm": None, "concurrent": None},
        "cache": {"exact": False, "semantic": False},
        **changes,
    }
    return config.model_copy(update={"apps": apps})


def _paid(config: SwitchyardConfig, models: list[str]) -> bool:
    """Whether any of the models costs money, which `make reproduce` leaves out."""
    for model in models:
        for binding in config.bindings_for(model):
            provider = config.provider(binding.provider)
            if provider is not None and provider.paid:
                return True
    return False


def _real(config: SwitchyardConfig, models: list[str]) -> bool:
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
    is killed partway would otherwise lose tasks it has already paid for."""

    keep: Callable[[dict[str, Any]], None] | None = None

    async def run_task(self, task: Task, lease: str) -> TaskResult:
        result = await super().run_task(task, lease)
        if self.keep is not None:
            self.keep(asdict(result))
        return result


async def _arm(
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
) -> dict[str, Any]:
    """One arm over AgentLoop's tasks, or over captured sessions when it is given them."""
    env = dict(os.environ)
    guard = SpendGuard(env, run_cap_nusd=usd_to_nusd(Decimal(repr(max_usd))), run_id=run_id)
    async with in_process(config, catalog, env) as client:
        # Every arm replays the same requests, so each opens its prompts with its own
        # reference, or a later arm would read the prompt caches an earlier one wrote.
        if sessions is not None:
            replay = Replay(
                client, config, catalog, model, run_id, policy, guard, lease_usd, salt=run_id
            )
            return await replay.replay(sessions)
        loop = RecordedLoop(
            client, config, catalog, model, run_id, policy, guard, lease_usd, salt=run_id, keep=keep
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
    order: list[str] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """The arms E7 can run on this config, and the reason each other arm cannot.

    The escalation arm routes with `base` and moves a session in trouble to
    `escalate`, with the thresholds in `escalation` over the defaults, all of
    which its settings record, and the cascade's `trouble` verifier reads the
    same thresholds. With `order`, only the arms it names run, in its order.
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
    if order is not None:
        unknown = [name for name in order if name not in ARMS]
        if unknown:
            raise ValueError(f"E7 has no arm {', '.join(unknown)}")
        for name in [n for n in arms if n not in order]:
            del arms[name]
            skipped[name] = "the run did not ask for it"
        arms = {name: arms[name] for name in order if name in arms}
    return arms, skipped


def paired(results: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """For each arm, how it and always-cheap or always-frontier fared on the tasks both ran.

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
        for other in PAIRED_WITH:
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


def _results(rows: list[dict[str, Any]]) -> list[TaskResult]:
    """Raw rows as the results AgentLoop gave, without what a run adds, such as its arm."""
    known = {f.name for f in fields(TaskResult)}
    return [TaskResult(**{k: v for k, v in row.items() if k in known}) for row in rows]


def _steps_by_model(rows: list[dict[str, Any]]) -> dict[str, int]:
    """How many of an arm's steps each model answered."""
    return dict(sorted(Counter(m for row in rows for m in row["models"] if m).items()))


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
    order: list[str] | None = None,
    resume: Path | None = None,
) -> dict[str, Any]:
    if not tasks and captured is None:
        raise ValueError("E7 needs AgentLoop tasks, captured sessions or both")
    if resume is not None and captured is not None:
        raise ValueError("only a run over AgentLoop's tasks can be resumed")
    arms, skipped = e7_arms(
        config,
        frontier=frontier,
        local_medium=local_medium,
        cascade=cascade,
        cheap=cheap,
        escalate=escalate,
        escalation=escalation,
        base=base,
        order=order,
    )
    used = [str(a["model"]) for a in arms.values() if a["model"] != "switchyard/auto"]
    used += (
        [b.id for b in config.models if b.enabled]
        if any(a["policy"] for a in arms.values())
        else []
    )
    settings = _settings(arms, tasks, captured, max_usd)
    if _paid(config, used):
        settings["paid"] = "true"
    earlier = resuming.load(resume, arms) if resume is not None else None
    if earlier is not None:
        settings["resumed"] = f"{earlier.run_id} at {earlier.commit}"
    run = Run("e7", root=root, settings=settings)
    rows: list[dict[str, Any]] = []
    replayed: list[dict[str, Any]] = []
    solved: dict[str, list[dict[str, Any]]] = {}
    for name, arm in arms.items():
        play = functools.partial(
            _arm,
            _with_app(config, arm.get("app", {})),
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
            kept = earlier.kept(name, wanted) if earlier is not None else []
            if kept:
                run.raw(kept)
            done = {str(r["task"]) for r in kept}
            report = await play(
                [t for t in tasks if t.id not in done],
                run_id=f"{run.run_id}-{name}",
                keep=functools.partial(_write_task, run, name),
            )
            results = sorted([*kept, *report["results"]], key=lambda r: wanted.index(r["task"]))
            totals = summarize(_results(results))
            if "stopped" in report["metrics"]:
                totals["stopped"] = report["metrics"]["stopped"]
            row = {"arm": name, **totals, "steps_by_model": _steps_by_model(results)}
            # The lease is this run's own, so it covers only the tasks this run played.
            row["lease"] = report["lease"]
            if earlier is not None and kept:
                row["kept"] = {
                    "run_id": earlier.run_id,
                    "commit": earlier.commit,
                    "tasks": len(kept),
                }
                run.notes.append(earlier.note(name, len(kept)))
            rows.append(row)
            solved[name] = results
            whole = {"metrics": totals, "results": results}
            run.notes += _stopped(f"The arm {name}", whole, len(tasks), "tasks")
        if captured is not None:
            run_id = f"{run.run_id}-{name}-captured"
            report = await play([], run_id=run_id, sessions=captured.sessions)
            run.raw([{"arm": name, "captured": captured.app, **r} for r in report["results"]])
            replayed.append({"arm": name, **report["metrics"], "lease": report["lease"]})
            run.notes += _stopped(f"The arm {name}", report, len(captured.sessions), "sessions")
    status = "measured" if _real(config, used) else "dry_run"
    if tasks:
        run.notes.append(f"AgentLoop's {len(tasks)} tasks ran with a lease for each arm.")
    if captured is not None:
        run.notes.append(captured.note())
    run.notes += [f"The arm {name} was skipped, because {why}." for name, why in skipped.items()]
    if status == "dry_run":
        run.notes.append(
            "Every model here is a fake, so this checks the pipeline and measures nothing."
        )
    compared = paired(solved)
    for row in rows:
        if row["arm"] in compared:
            row["paired"] = compared[row["arm"]]
    metrics: dict[str, Any] = {"arms": rows, "skipped": skipped, "tasks": len(tasks)}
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


def _write_task(run: Run, arm: str, result: dict[str, Any]) -> None:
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


def _stopped(who: str, report: dict[str, Any], total: int, what: str) -> list[str]:
    """A note for an arm or variant that the spend guard stopped before its last item."""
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
    if _paid(config, enabled if model.startswith("switchyard/") else [model]):
        settings["paid"] = "true"
    run = Run("e6", root=root, settings=settings)
    loops: dict[str, dict[str, Any]] = {}
    replays: dict[str, dict[str, Any]] = {}
    for name, changes in E6_VARIANTS.items():
        changed = _with_app(config, changes)
        lease = lease_usd if lease_usd is not None else max_usd
        play = functools.partial(
            _arm, changed, catalog, model=model, policy=None, max_usd=max_usd, lease_usd=lease
        )
        if tasks:
            report = await play(tasks, run_id=f"{run.run_id}-{name}")
            run.raw([{"variant": name, **r} for r in report["results"]])
            loops[name] = report
            run.notes += _stopped(f"The variant {name}", report, len(tasks), "tasks")
        if captured is not None:
            run_id = f"{run.run_id}-{name}-captured"
            report = await play([], run_id=run_id, sessions=captured.sessions)
            run.raw([{"variant": name, "captured": captured.app, **r} for r in report["results"]])
            replays[name] = report
            run.notes += _stopped(f"The variant {name}", report, len(captured.sessions), "sessions")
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
    status = "measured" if _real(config, [b.id for b in config.models if b.enabled]) else "dry_run"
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
