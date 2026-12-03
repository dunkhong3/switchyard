"""`switchyard dataset build`, which turns an app's captured traffic into a personal suite (design section 14.1)."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import typer

from switchyard.cli.runtime import load_all
from switchyard.evals.dataset import build_dataset
from switchyard.evals.suites import PERSONAL_DIR

dataset_app = typer.Typer(
    help="Build personal eval suites from captured traffic.", no_args_is_help=True
)


def since_moment(text: str, now: datetime) -> datetime:
    """A moment from '14d', '12h' or a date such as 2026-11-01."""
    found = re.fullmatch(r"(\d+)([dh])", text.strip())
    if found:
        amount, unit = int(found.group(1)), found.group(2)
        return now - (timedelta(days=amount) if unit == "d" else timedelta(hours=amount))
    try:
        return datetime.fromisoformat(text).replace(tzinfo=UTC)
    except ValueError as exc:
        raise typer.BadParameter(f"{text!r} is neither like 14d nor a date") from exc


@dataset_app.command("build")
def build_cmd(
    app: str = typer.Option(..., help="The app whose captured traffic to use"),
    since: str = typer.Option("14d", help="How far back, such as 14d, 12h or 2026-11-01"),
    name: str | None = typer.Option(None, help="The suite's name, personal_<app> by default"),
    out: Path = typer.Option(PERSONAL_DIR, help="Where personal suites live"),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Write a suite of the app's distinct captured requests, judged against the answers it used."""
    cfg, _ = load_all(config)
    summary = build_dataset(cfg, app, since_moment(since, datetime.now(UTC)), out, name)
    typer.echo(json.dumps(summary, indent=2))
