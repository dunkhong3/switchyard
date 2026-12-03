"""Experiments E6 and E7 on agent work, over the AgentLoop suite (design section 15, M16).

E7 asks whether routing helps agents. It runs the 40 AgentLoop tasks under
'always_frontier', which pins every step to the frontier model,
'always_local_medium', which pins them to the local medium model, the
'balanced' policy and a cascade policy, each with a lease of its own whose
closing summary the report keeps, and it reports the success rate, the cost
per success, steps, escalations and the time per task. An arm whose model or
policy is not configured is skipped with its reason.

E6 asks what caching and stickiness save in agent sessions. It replays the
same tasks under 'provider_caching', where the gateway adds no cache plans
and sessions never stick to a model, then adds the gateway's breakpoints and
cache keys, then stickiness, then compaction, and it reports the cost per
session and the share of input tokens served from cache for each, with the
change in success rate that compaction brings. 'no_cache_hints' is worked
out from the first arm by pricing its cached tokens as if nothing had been
cached, because a provider's automatic caching cannot be turned off.

Both run against fakes as dry runs, which check every step of the pipeline
and measure nothing, until a config with real models runs them, and their
replay of captured personal traffic waits on H6, which is why the design
publishes them as aggregates only once H6 is done.
"""

from __future__ import annotations

import os
from decimal import Decimal
from pathlib import Path
from typing import Any

from switchyard.agentloop.runner import AgentLoop
from switchyard.agentloop.tasks import Task
from switchyard.bench.plots import e6_plot, e7_plot
from switchyard.bench.publish import write_report
from switchyard.bench.runs import Run, environment
from switchyard.core.config import SwitchyardConfig
from switchyard.cost.catalog import Catalog
from switchyard.cost.money import usd_to_nusd
from switchyard.evals.inprocess import in_process
from switchyard.evals.spend import SpendGuard
from switchyard.routing.virtual import all_policies

APP = "eval"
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


def _real(config: SwitchyardConfig, models: list[str]) -> bool:
    """Whether any of the models is served by something other than a fake."""
    for model in models:
        for binding in config.bindings_for(model):
            provider = config.provider(binding.provider)
            if provider is not None and (provider.kind != "fake" or provider.simulate_paid):
                return True
    return False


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
) -> dict[str, Any]:
    env = dict(os.environ)
    guard = SpendGuard(env, run_cap_nusd=usd_to_nusd(Decimal(repr(max_usd))), run_id=run_id)
    async with in_process(config, catalog, env) as client:
        loop = AgentLoop(client, config, catalog, model, run_id, policy, guard, lease_usd)
        return await loop.run(tasks)


def e7_arms(
    config: SwitchyardConfig,
    *,
    frontier: str | None,
    local_medium: str | None,
    cascade: str | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """The arms E7 can run on this config, and the reason each other arm cannot."""
    enabled = {b.id for b in config.models if b.enabled}
    policies = all_policies(config.policies)
    arms: dict[str, dict[str, Any]] = {}
    skipped: dict[str, str] = {}
    for name, model in (("always_frontier", frontier), ("always_local_medium", local_medium)):
        if model and model in enabled:
            arms[name] = {"model": model, "policy": None}
        else:
            skipped[name] = f"{model or 'no model'} is not an enabled model"
    arms["balanced"] = {"model": "switchyard/auto", "policy": "balanced"}
    if cascade and cascade in policies and policies[cascade].type == "cascade":
        arms["cascade"] = {"model": "switchyard/auto", "policy": cascade}
    else:
        skipped["cascade"] = f"{cascade or 'no policy'} is not a cascade policy in the config"
    return arms, skipped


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
    lease_usd: float = 5.0,
) -> dict[str, Any]:
    arms, skipped = e7_arms(config, frontier=frontier, local_medium=local_medium, cascade=cascade)
    run = Run(
        "e7",
        root=root,
        settings={"arms": str(arms), "tasks": str(len(tasks)), "max_usd": str(max_usd)},
    )
    prepared = _with_app(config, {})
    rows: list[dict[str, Any]] = []
    for name, arm in arms.items():
        report = await _arm(
            prepared,
            catalog,
            tasks,
            model=arm["model"],
            policy=arm["policy"],
            run_id=f"{run.run_id}-{name}",
            max_usd=max_usd,
            lease_usd=lease_usd,
        )
        run.raw([{"arm": name, **r} for r in report["results"]])
        rows.append({"arm": name, **report["metrics"], "lease": report["lease"]})
    used = [str(a["model"]) for a in arms.values() if a["model"] != "switchyard/auto"]
    used += (
        [b.id for b in config.models if b.enabled]
        if any(a["policy"] for a in arms.values())
        else []
    )
    status = "measured" if _real(config, used) else "dry_run"
    run.notes.append(
        "AgentLoop's 40 tasks with a lease for each arm; the replay of captured trading-agent prompts waits on H6."
    )
    run.notes += [f"The arm {name} was skipped, because {why}." for name, why in skipped.items()]
    if status == "dry_run":
        run.notes.append(
            "Every model here is a fake, so this checks the pipeline and measures nothing."
        )
    metrics = {"arms": rows, "skipped": skipped, "tasks": len(tasks)}
    e7_plot(metrics, run.folder / "success_vs_cost.png")
    summary = run.finish(status, metrics, environment_=environment())
    write_report(run.folder, summary)
    return summary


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


async def run_e6(
    config: SwitchyardConfig,
    catalog: Catalog,
    tasks: list[Task],
    *,
    root: Path = Path("results"),
    model: str = "switchyard/auto",
    max_usd: float = 5.0,
    lease_usd: float = 5.0,
) -> dict[str, Any]:
    run = Run("e6", root=root, settings={"model": model, "tasks": str(len(tasks))})
    rows: list[dict[str, Any]] = []
    first: dict[str, Any] | None = None
    for name, changes in E6_VARIANTS.items():
        report = await _arm(
            _with_app(config, changes),
            catalog,
            tasks,
            model=model,
            policy=None,
            run_id=f"{run.run_id}-{name}",
            max_usd=max_usd,
            lease_usd=lease_usd,
        )
        first = first or report
        run.raw([{"variant": name, **r} for r in report["results"]])
        metrics = report["metrics"]
        rows.append(
            {
                "variant": name,
                "cost_per_session_usd": metrics["cost_usd"] / max(metrics["tasks"], 1),
                "cache_hit_rate": metrics["cache_hit_rate"],
                "success_rate": metrics["success_rate"],
                "seconds": metrics["seconds"],
                "lease": report["lease"],
            }
        )
    assert first is not None
    rows.insert(
        0,
        {
            "variant": "no_cache_hints",
            "cost_per_session_usd": _uncached_cost(first, catalog) / max(len(tasks), 1),
            "cache_hit_rate": 0.0,
            "success_rate": rows[0]["success_rate"],
            "worked_out": "from provider_caching, with cached tokens priced as uncached",
        },
    )
    by_name = {r["variant"]: r for r in rows}
    change = (
        by_name["compaction"]["success_rate"]["value"]
        - by_name["stickiness"]["success_rate"]["value"]
    )
    status = "measured" if _real(config, [b.id for b in config.models if b.enabled]) else "dry_run"
    run.notes.append(
        "AgentLoop sessions replayed under each caching variant; the replay of captured sessions waits on H6."
    )
    if status == "dry_run":
        run.notes.append(
            "Every model here is a fake, whose prefix cache ignores cache plans, so this checks the pipeline and measures nothing."
        )
    out = {"variants": rows, "compaction_success_change": change, "tasks": len(tasks)}
    e6_plot(out, run.folder / "cost_waterfall.png")
    summary = run.finish(status, out, environment_=environment())
    write_report(run.folder, summary)
    return summary
