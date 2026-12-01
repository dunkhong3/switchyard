"""`switchyard explain <request_id>`, which says what the router chose for a request and why (design section 7.10)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import typer
from sqlalchemy import select

from switchyard.cli.runtime import load_all
from switchyard.routing.trace import render_explain
from switchyard.telemetry.ledger.db import make_engine
from switchyard.telemetry.ledger.migrate import migrate
from switchyard.telemetry.ledger.schema import attempts, decisions, requests


async def load_rows(
    db_url: str, request_id: str
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[dict[str, Any]]]:
    """The request row, its decision trace and its attempts, straight from the ledger."""
    engine = make_engine(db_url)
    try:
        async with engine.connect() as conn:
            req = (
                (await conn.execute(select(requests).where(requests.c.id == request_id)))
                .mappings()
                .first()
            )
            dec = (
                (await conn.execute(select(decisions).where(decisions.c.request_id == request_id)))
                .mappings()
                .first()
            )
            tries = (
                (
                    await conn.execute(
                        select(attempts)
                        .where(attempts.c.request_id == request_id)
                        .order_by(attempts.c.n)
                    )
                )
                .mappings()
                .all()
            )
    finally:
        await engine.dispose()
    trace = json.loads(dec["trace_json"]) if dec is not None else None
    return (dict(req) if req is not None else None), trace, [dict(a) for a in tries]


def explain(
    request_id: str = typer.Argument(..., help="The ID from the x-switchyard-request-id header."),
    config: str | None = typer.Option(None, "--config"),
    as_json: bool = typer.Option(False, "--json", help="Print the stored trace as JSON instead."),
) -> None:
    """Print the choice and why, the candidates, what happened and what other models would have cost."""
    cfg, _ = load_all(config)
    migrate(cfg.storage.db_url)
    req, trace, tries = asyncio.run(load_rows(cfg.storage.db_url, request_id))
    if req is None:
        typer.echo(f"no request {request_id} in the ledger", err=True)
        raise typer.Exit(1)
    if trace is None:
        typer.echo(f"request {request_id} has no decision trace", err=True)
        raise typer.Exit(1)
    if as_json:
        typer.echo(json.dumps(trace, indent=2, sort_keys=True))
        return
    typer.echo(render_explain(req, trace, tries), nl=False)
