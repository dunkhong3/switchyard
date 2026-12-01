"""`switchyard eval run`, `switchyard eval report` and `switchyard eval smoke` (design section 14.3)."""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import typer
import yaml

from switchyard.api.app import create_app
from switchyard.cli.runtime import load_all, load_env
from switchyard.core.config import AuthConfig, SwitchyardConfig
from switchyard.core.config_load import parse_config
from switchyard.cost.catalog import Catalog, load_catalog
from switchyard.evals.reports import write_report
from switchyard.evals.runner import PreflightRefused, Runner, RunSettings
from switchyard.execution.gateway import Gateway
from switchyard.telemetry.logging import configure_logging

eval_app = typer.Typer(help="Run eval suites and report on them.", no_args_is_help=True)
SMOKE_PROFILE = Path("tests/fixtures/fake_profiles/default.yaml")


@asynccontextmanager
async def in_process(
    config: SwitchyardConfig, catalog: Catalog, env: dict[str, str]
) -> AsyncIterator[httpx.AsyncClient]:
    """A gateway inside this process, reachable only through an in-memory transport, so it needs no key."""
    # An eval is a batch, so the gateway serving it turns nobody away for
    # event-loop lag, which would only be the runner's own work.
    admission = config.reliability.admission.model_copy(update={"shed_loop_lag_ms": 60_000.0})
    reliability = config.reliability.model_copy(update={"admission": admission})
    config = config.model_copy(update={"auth": AuthConfig(mode="none"), "reliability": reliability})
    configure_logging(config.telemetry.logging.level, config.telemetry.logging.file)
    gateway = Gateway(config, catalog, env=env)
    app = create_app(gateway, None)
    await gateway.start()
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(
            transport=transport, base_url="http://eval.local", timeout=600
        ) as client:
            yield client
    finally:
        await gateway.stop()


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


def smoke_config(folder: Path) -> SwitchyardConfig:
    """Two fake models with the default planted skills, sped up, and an eval app without limits."""
    folder.mkdir(parents=True, exist_ok=True)
    profile: dict[str, Any] = yaml.safe_load(SMOKE_PROFILE.read_text())
    profile["time_scale"] = 0.01
    fast = folder / "fake_profile.yaml"
    fast.write_text(yaml.safe_dump(profile))
    raw = {
        "version": 1,
        "seed": 1234,
        "auth": {"mode": "none"},
        "storage": {"db_url": f"sqlite+aiosqlite:///{folder / 'eval-smoke.db'}"},
        "telemetry": {"logging": {"level": "warning", "file": None}},
        "catalog": "catalog/models.yaml",
        "providers": [
            {
                "id": "fake-local",
                "kind": "fake",
                "profile_file": str(fast),
                "local": True,
                "pass_eval_metadata": True,
            },
            {
                "id": "fake-api",
                "kind": "fake",
                "profile_file": str(fast),
                "pass_eval_metadata": True,
            },
        ],
        "models": [
            {"id": "fake/small", "provider": "fake-local"},
            {"id": "fake/large", "provider": "fake-api"},
        ],
        "apps": {
            "default": {},
            "eval": {
                "cache": {"exact": False, "semantic": False},
                "loop_guard": False,
                "limits": {"rpm": None, "tpm": None, "concurrent": None},
            },
        },
        "router": {"embedder": {"model": "hash"}, "artifacts_dir": str(folder / "artifacts")},
    }
    return parse_config(raw, env={})


def prepare_smoke(out: Path) -> tuple[RunSettings, SwitchyardConfig, Catalog]:
    out.mkdir(parents=True, exist_ok=True)
    config = smoke_config(out)
    settings = RunSettings(
        suites=["smoke"],
        models=["fake/small", "fake/large"],
        out_dir=out,
        cache_path=out / "responses.sqlite",
        spend_path=out / "dev_spend.json",
    )
    return settings, config, load_catalog(config.catalog)


async def run_smoke(settings: RunSettings, config: SwitchyardConfig, catalog: Catalog) -> Any:
    async with in_process(config, catalog, {}) as client:
        return await Runner(settings, config, catalog, client, {}).run()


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
