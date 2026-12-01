"""`switchyard eval run`, `switchyard eval report` and `switchyard eval smoke` (design section 14.3)."""

from __future__ import annotations

import asyncio
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import typer

from switchyard.cli.runtime import load_all, load_env
from switchyard.core.config import SwitchyardConfig
from switchyard.cost.catalog import Catalog
from switchyard.evals.inprocess import in_process, prepare_smoke, run_smoke, smoke_config
from switchyard.evals.reports import write_report
from switchyard.evals.runner import PreflightRefused, Runner, RunSettings

eval_app = typer.Typer(help="Run eval suites and report on them.", no_args_is_help=True)
__all__ = ["eval_app", "in_process", "prepare_smoke", "run_smoke", "smoke_config"]


async def _run(
    settings: RunSettings,
    config: SwitchyardConfig,
    catalog: Catalog,
    url: str | None,
    key: str | None,
) -> Any:
    env = dict(os.environ)
    if url is not None:
        headers = {"authorization": f"Bearer {key}"} if key else {}
        async with httpx.AsyncClient(base_url=url, timeout=600) as client:
            return await Runner(settings, config, catalog, client, env, headers).run()
    async with in_process(config, catalog, env) as client:
        return await Runner(settings, config, catalog, client, env).run()


def _split(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


@eval_app.command("run")
def run(
    suite: str = typer.Option(..., "--suite", help="Suite names, separated by commas."),
    models: str = typer.Option(..., "--models", help="Concrete model IDs, separated by commas."),
    repeats: int = typer.Option(1, "--repeats"),
    concurrency: int = typer.Option(16, "--concurrency"),
    max_usd: float | None = typer.Option(None, "--max-usd", help="Cap on paid spend for this run."),
    out: Path | None = typer.Option(None, "--out"),
    yes: bool = typer.Option(
        False, "--yes", help="Run what fits even if the estimate is over the cap."
    ),
    judge_model: str | None = typer.Option(None, "--judge-model"),
    reference_model: str | None = typer.Option(None, "--reference-model"),
    gateway_url: str | None = typer.Option(
        None, "--gateway-url", help="Use a running gateway instead."
    ),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Answer every item of the suites with every model, through the gateway as app eval."""
    cfg, catalog = load_all(config)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    settings = RunSettings(
        suites=_split(suite),
        models=_split(models),
        out_dir=out or Path("results/evals") / run_id,
        repeats=repeats,
        concurrency=concurrency,
        max_usd=max_usd,
        yes=yes,
        judge_model=judge_model,
        reference_model=reference_model,
        run_id=run_id,
    )
    try:
        result = asyncio.run(
            _run(settings, cfg, catalog, gateway_url, os.environ.get("SWITCHYARD_EVAL_KEY"))
        )
    except PreflightRefused as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    write_report(result.out_dir, cfg)
    typer.echo(
        f"{len(result.cells)} cells in {result.out_dir}, ${result.spent_usd:.4f} spent, {result.refusals} refused"
    )


@eval_app.command("report")
def report(
    out: Path = typer.Argument(..., help="A run's output folder."),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Write report.md, report.html and report.png for a finished run."""
    cfg = load_all(config)[0] if config else None
    write_report(out, cfg)
    typer.echo((out / "report.md").read_text())


@eval_app.command("smoke")
def smoke(out: Path | None = typer.Option(None, "--out")) -> None:
    """Run the smoke suite on the fakes and check every interval against the planted skills."""
    load_env()
    folder = out or Path("results/evals") / f"smoke-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    settings, config, catalog = prepare_smoke(folder)
    result = asyncio.run(run_smoke(settings, config, catalog))
    groups, _ = write_report(result.out_dir, config)
    typer.echo((result.out_dir / "report.md").read_text())
    missed = [g for g in groups if g.contains_planted is False]
    for g in missed:
        typer.echo(
            f"{g.model} on {g.task}: {g.accepted}/{g.n} does not cover the planted {g.planted:.2f}",
            err=True,
        )
    if missed:
        sys.exit(1)
    typer.echo(f"every interval contains its planted skill, report in {result.out_dir}")
