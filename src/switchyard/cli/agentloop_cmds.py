"""`switchyard agentloop run`, which runs the AgentLoop suite against the gateway (design section 14.1.1).

It uses the gateway at `--gateway-url` with the key in `SWITCHYARD_EVAL_KEY`,
or else starts one in this process from the config, as `switchyard eval run`
does, so budgets never live in two processes at once. Paid models go through
the dev spend guard, capped for the run at `--max-usd`, and the run's lease
caps it at `--lease-usd` inside the gateway as well. The report lands in
`results/agentloop/<run_id>/report.json`.
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import typer

from switchyard.agentloop.hard import hard_tasks
from switchyard.agentloop.runner import AgentLoop
from switchyard.agentloop.tasks import Task, load_tasks
from switchyard.agentloop.variants import variants
from switchyard.cli.runtime import load_all, load_env
from switchyard.core.config import SwitchyardConfig
from switchyard.cost.catalog import Catalog
from switchyard.cost.money import usd_to_nusd
from switchyard.evals.inprocess import in_process
from switchyard.evals.spend import SpendGuard

agentloop_app = typer.Typer(help="Run the AgentLoop suite of agent tasks.", no_args_is_help=True)


def select(tasks: list[Task], spec: str) -> list[Task]:
    """Every task, one level such as 'l2', tasks named by ID and separated by commas, the
    variants or the hard tier, or several of these joined with '+'.

    'variants' is the generated level 5, which 'variants:<count>:<seed>' sizes and seeds, and
    'hard' is the returns desk of level 6, which 'hard:<count>:<seed>:<difficulty>' sizes,
    seeds and sets from one to five (ADR 0032).
    """
    if "+" in spec:
        joined = [task for part in spec.split("+") for task in select(tasks, part.strip())]
        if len({t.id for t in joined}) < len(joined):
            raise typer.BadParameter(f"{spec} names a task twice")
        return joined
    if spec == "all":
        return tasks
    if spec == "variants" or spec.startswith("variants:"):
        parts = [int(p) for p in spec.split(":")[1:]]
        return variants(*parts[:2])
    if spec == "hard" or spec.startswith("hard:"):
        parts = [int(p) for p in spec.split(":")[1:]]
        return hard_tasks(*parts[:3])
    if spec in ("l1", "l2", "l3", "l4"):
        return [t for t in tasks if t.level == int(spec[1])]
    wanted = [s.strip() for s in spec.split(",") if s.strip()]
    known = {t.id: t for t in tasks}
    missing = [w for w in wanted if w not in known]
    if missing:
        raise typer.BadParameter(f"no AgentLoop task {', '.join(missing)}")
    return [known[w] for w in wanted]


async def run(
    config: SwitchyardConfig,
    catalog: Catalog,
    tasks: list[Task],
    *,
    model: str,
    policy: str | None,
    max_usd: float,
    lease_usd: float,
    run_id: str,
    gateway_url: str | None = None,
    key: str | None = None,
) -> dict[str, Any]:
    env = dict(os.environ)
    guard = SpendGuard(env, run_cap_nusd=usd_to_nusd(Decimal(repr(max_usd))), run_id=run_id)
    if gateway_url is not None:
        headers = {"authorization": f"Bearer {key}"} if key else {}
        async with httpx.AsyncClient(base_url=gateway_url, timeout=600) as client:
            loop = AgentLoop(
                client, config, catalog, model, run_id, policy, guard, lease_usd, headers
            )
            return await loop.run(tasks)
    async with in_process(config, catalog, env) as client:
        loop = AgentLoop(client, config, catalog, model, run_id, policy, guard, lease_usd)
        return await loop.run(tasks)


@agentloop_app.command("run")
def run_cmd(
    policy: str | None = typer.Option(None, help="Routing policy, which needs the virtual model"),
    model: str = typer.Option("switchyard/auto", help="A virtual model, or a model to pin"),
    tasks: str = typer.Option(
        "all", help="all, a level such as l2, task IDs, variants:40:1 or hard:20:1:4"
    ),
    max_usd: float = typer.Option(2.0, help="Most this run may spend on paid models"),
    lease_usd: float = typer.Option(5.0, help="The run's lease, which the gateway enforces"),
    gateway_url: str | None = typer.Option(
        None, help="A running gateway, instead of one in process"
    ),
    out: Path = typer.Option(Path("results/agentloop"), help="Folder for the run's report"),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Run AgentLoop tasks and write their report, with success rate and cost per success."""
    load_env()
    cfg, catalog = load_all(config)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    report = asyncio.run(
        run(
            cfg,
            catalog,
            select(load_tasks(), tasks),
            model=model,
            policy=policy,
            max_usd=max_usd,
            lease_usd=lease_usd,
            run_id=run_id,
            gateway_url=gateway_url,
            key=os.environ.get("SWITCHYARD_EVAL_KEY"),
        )
    )
    folder = out / run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps(report, indent=2))
    typer.echo(json.dumps({"report": str(folder / "report.json"), **report["metrics"]}, indent=2))
