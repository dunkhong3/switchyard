"""`switchyard ledger`, which exports, prunes, vacuums and summarizes the ledger (design section 13.7).

`export` and `vacuum` work on the database file alone, and `prune`, `summary`
and `nightly` read the config for retention and budgets. The gateway runs the
same steps itself every night, so these are for a first export of past days,
a run by hand, or `vacuum --full`, which rewrites the whole file and so needs
the gateway stopped.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import typer

from switchyard.cli.runtime import load_all, load_env
from switchyard.core.config import SwitchyardConfig
from switchyard.execution.gateway import Gateway
from switchyard.execution.nightly import facts, render, run_nightly
from switchyard.telemetry.ledger.db import sqlite_path
from switchyard.telemetry.ledger.export import export
from switchyard.telemetry.ledger.migrate import migrate
from switchyard.telemetry.ledger.retention import auto_vacuum, prune, vacuum

ledger_app = typer.Typer(help="Export, prune and summarize the ledger.", no_args_is_help=True)


def _day(text: str | None, default: date) -> date:
    if text is None:
        return default
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise typer.BadParameter(f"{text!r} is not a date like 2026-11-01") from exc


def _file(cfg: SwitchyardConfig) -> Path:
    path = sqlite_path(cfg.storage.db_url)
    if path is None or not path.exists():
        raise typer.BadParameter(f"no SQLite ledger at {cfg.storage.db_url}")
    return path


@ledger_app.command("export")
def export_cmd(
    since: str = typer.Option(..., help="First day to export, such as 2026-11-01"),
    until: str | None = typer.Option(None, help="Day after the last one, tomorrow by default"),
    out: Path = typer.Option(Path("var/exports"), help="Folder for the Parquet files"),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Write the ledger's rows to Parquet, one folder for each day."""
    cfg, _ = load_all(config)
    today = datetime.now(UTC).date()
    counts = export(_file(cfg), out, _day(since, today), _day(until, today + timedelta(days=1)))
    typer.echo(json.dumps({"out": str(out), "rows": counts}, indent=2))


@ledger_app.command("prune")
def prune_cmd(config: str | None = typer.Option(None, "--config")) -> None:
    """Delete rows past their retention, then give the freed pages back."""
    cfg, _ = load_all(config)
    path = _file(cfg)
    pruned = prune(path, cfg, datetime.now(UTC))
    free = vacuum(path)
    typer.echo(
        json.dumps(
            {
                "requests": pruned.requests,
                "payloads": pruned.payloads,
                "embeddings": pruned.embeddings,
                "free_pages": free,
            }
        )
    )


@ledger_app.command("vacuum")
def vacuum_cmd(
    full: bool = typer.Option(
        False, "--full", help="Rewrite the file, which needs the gateway stopped"
    ),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Give free pages back to the disk, and with --full turn incremental vacuum on for good."""
    cfg, _ = load_all(config)
    path = _file(cfg)
    free = vacuum(path, full=full)
    mode = {0: "off", 1: "full", 2: "incremental"}.get(auto_vacuum(path), "unknown")
    typer.echo(json.dumps({"free_pages_before": free, "auto_vacuum": mode}))


def _gateway(config: str | None) -> Gateway:
    load_env()
    cfg, catalog = load_all(config)
    migrate(cfg.storage.db_url)
    # The nightly job is what this runs by hand, so the gateway's own copy stays off.
    nightly = cfg.storage.nightly.model_copy(update={"enabled": False})
    storage = cfg.storage.model_copy(update={"nightly": nightly})
    return Gateway(cfg.model_copy(update={"storage": storage}), catalog)


@ledger_app.command("summary")
def summary_cmd(
    day: str | None = typer.Option(None, "--date", help="UTC day, yesterday by default"),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Print one day's summary without exporting or pruning anything."""
    gw = _gateway(config)
    when = _day(day, datetime.now(UTC).date() - timedelta(days=1))

    async def go() -> str:
        await gw.start()
        try:
            return render(await facts(gw, when))
        finally:
            await gw.stop()

    typer.echo(asyncio.run(go()))


@ledger_app.command("nightly")
def nightly_cmd(
    day: str | None = typer.Option(None, "--date", help="UTC day, yesterday by default"),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Run the nightly job now, which exports, prunes, vacuums and writes the summary."""
    gw = _gateway(config)
    when = _day(day, datetime.now(UTC).date() - timedelta(days=1))

    async def go() -> dict[str, object]:
        await gw.start()
        try:
            return await run_nightly(gw, when)
        finally:
            await gw.stop()

    typer.echo(json.dumps(asyncio.run(go()), indent=2, default=str))


async def _pii_scan(db_url: str, app: str) -> dict[str, object]:
    """How many of an app's stored requests the personal-data detector flags, by kind."""
    from collections import Counter

    from sqlalchemy import select

    from switchyard.core.types import CanonicalRequest
    from switchyard.execution.records import decompress
    from switchyard.privacy.pii import personal_data
    from switchyard.telemetry.ledger.db import make_engine
    from switchyard.telemetry.ledger.schema import payloads, requests

    engine = make_engine(db_url)
    query = (
        select(payloads.c.request_zst)
        .join(requests, requests.c.id == payloads.c.request_id)
        .where(requests.c.app == app)
    )
    try:
        async with engine.connect() as conn:
            rows = (await conn.execute(query)).all()
    finally:
        await engine.dispose()
    kinds: Counter[str] = Counter()
    flagged = 0
    for (blob,) in rows:
        found = personal_data(CanonicalRequest.model_validate(decompress(blob)))
        flagged += bool(found)
        kinds.update(found)
    return {
        "app": app,
        "requests": len(rows),
        "flagged": flagged,
        "kinds": dict(sorted(kinds.items())),
    }


@ledger_app.command("pii-scan")
def pii_scan(
    app: str = typer.Option("lha", help="The app whose stored requests to scan"),
    out: Path | None = typer.Option(None, help="Also write the counts to this file"),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Count an app's stored requests in which the personal-data detector finds anything.

    Only counts leave the ledger, never the content, so the summary can be published."""
    cfg, _ = load_all(config)
    summary = asyncio.run(_pii_scan(cfg.storage.db_url, app))
    text = json.dumps(summary, indent=2, sort_keys=True)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")
    typer.echo(text)
