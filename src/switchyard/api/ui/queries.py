"""What the admin pages read from the ledger and the gateway, kept apart from how the pages look."""

from __future__ import annotations

import json
from datetime import UTC, datetime, time
from typing import Any

from sqlalchemy import text

from switchyard.core.clock import utc_iso
from switchyard.cost.money import format_usd
from switchyard.execution.gateway import Gateway
from switchyard.execution.lookup import request_summary
from switchyard.execution.records import decompress
from switchyard.execution.roles import LAST, NAME_THEM

LIST_LIMIT = 50


def _usd(nusd: Any) -> str:
    return format_usd(int(nusd or 0))


async def today(gw: Gateway) -> dict[str, Any]:
    """Today's traffic, spend and savings by app, in UTC, and what needs a human's attention."""
    since = utc_iso(datetime.combine(gw.clock.now().astimezone(UTC).date(), time(), UTC))
    async with gw.db.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT app, COUNT(*), SUM(status = 'error'), SUM(COALESCE(cost_nusd, 0)), "
                    "SUM(COALESCE(cache_savings_nusd, 0)) FROM requests "
                    "WHERE received_at >= :since AND status != 'dry_run' GROUP BY app ORDER BY app"
                ),
                {"since": since},
            )
        ).fetchall()
    apps = [
        {
            "app": r[0],
            "requests": int(r[1]),
            "errors": int(r[2] or 0),
            "cost_usd": _usd(r[3]),
            "savings_usd": _usd(r[4]),
        }
        for r in rows
    ]
    return {
        "since": since,
        "requests": sum(int(r[1]) for r in rows),
        "errors": sum(int(r[2] or 0) for r in rows),
        "cost_usd": _usd(sum(int(r[3] or 0) for r in rows)),
        "savings_usd": _usd(sum(int(r[4] or 0) for r in rows)),
        "apps": apps,
        "alerts": alerts(gw),
    }


def alerts(gw: Gateway) -> list[str]:
    """Budgets past their soft limit, approvals waiting, open breakers, degraded backends and apps
    whose roles the gateway can't recognize."""
    out: list[str] = []
    gov = gw.governance
    for budget_id in sorted(gov.book.accounts):
        status = gov.book.status(budget_id)
        if status["hard_reached"]:
            out.append(f"budget {budget_id} has reached its limit")
        elif status["soft_reached"]:
            out.append(f"budget {budget_id} has passed its soft limit")
    pending = gov.approvals.pending_count()
    if pending:
        out.append(f"{pending} approval(s) wait for a decision")
    for binding in gw.config.models:
        if binding.provider in gw.adapters and gw.breaker(binding.provider, binding.id).gauge == 2:
            out.append(f"the breaker for {binding.id} on {binding.provider} is open")
    for provider in gw.config.providers:
        if provider.local and gw.scraper.is_degraded(provider.id):
            out.append(f"{provider.id} has failed its last metrics scrapes")
    for name, new in gw.new_roles.too_many().items():
        out.append(
            f"{new} of the last {LAST} sessions of the app {name} had a role never seen before, so "
            f"the router can't learn from them, and to change that, {NAME_THEM}"
        )
    return out


async def search(
    gw: Gateway,
    *,
    app: str | None = None,
    model: str | None = None,
    status: str | None = None,
    request_id: str | None = None,
    limit: int = LIST_LIMIT,
) -> list[dict[str, Any]]:
    """The latest requests matching every filter given, newest first."""
    where = ["1 = 1"]
    params: dict[str, Any] = {"limit": limit}
    if app:
        where.append("app = :app")
        params["app"] = app
    if model:
        where.append("(final_model = :model OR requested_model = :model)")
        params["model"] = model
    if status:
        where.append("status = :status")
        params["status"] = status
    if request_id:
        where.append("id LIKE :prefix")
        params["prefix"] = request_id.replace("%", "").replace("_", "") + "%"
    sql = (
        "SELECT id, received_at, app, requested_model, final_model, status, task, "
        "cost_nusd, total_ms, session_id FROM requests WHERE "
        + " AND ".join(where)
        + " ORDER BY received_at DESC LIMIT :limit"
    )
    async with gw.db.connect() as conn:
        rows = (await conn.execute(text(sql), params)).mappings().all()
    return [{**dict(r), "cost_usd": _usd(r["cost_nusd"])} for r in rows]


async def decision(gw: Gateway, request_id: str) -> dict[str, Any] | None:
    """Everything the explorer shows for one request, or None when the ledger has no such request."""
    await gw.ledger.flush()
    summary = await request_summary(gw, request_id)
    if summary is None:
        return None
    async with gw.db.connect() as conn:
        row = (
            await conn.execute(
                text(
                    "SELECT trace_json, chosen_model, plan_type, propensity, explored "
                    "FROM decisions WHERE request_id = :id"
                ),
                {"id": request_id},
            )
        ).first()
        checks = (
            (
                await conn.execute(
                    text(
                        "SELECT step, verifier, score, passed FROM verifier_results "
                        "WHERE request_id = :id ORDER BY step, verifier"
                    ),
                    {"id": request_id},
                )
            )
            .mappings()
            .all()
        )
        payload = (
            await conn.execute(
                text(
                    "SELECT request_zst, response_zst, redacted FROM payloads "
                    "WHERE request_id = :id"
                ),
                {"id": request_id},
            )
        ).first()
        session = (
            await conn.execute(
                text("SELECT session_id FROM requests WHERE id = :id"), {"id": request_id}
            )
        ).scalar()
    trace = json.loads(row[0]) if row is not None and row[0] else None
    stored = None
    if payload is not None:
        stored = {
            "redacted": bool(payload[2]),
            "request": decompress(payload[0]) if payload[0] else None,
            "response": decompress(payload[1]) if payload[1] else None,
        }
    candidates = (trace or {}).get("candidates", [])
    return {
        "summary": summary,
        "session_id": session,
        "trace": trace,
        "chosen": row[1] if row is not None else None,
        "plan_type": row[2] if row is not None else None,
        "candidates": [c for c in candidates if not c.get("eliminated")],
        "eliminated": [c for c in candidates if c.get("eliminated")],
        "verifiers": [dict(c) for c in checks],
        "payload": stored,
    }


async def session_requests(gw: Gateway, session_id: str) -> list[dict[str, Any]]:
    await gw.ledger.flush()
    async with gw.db.connect() as conn:
        rows = (
            (
                await conn.execute(
                    text(
                        "SELECT id, received_at, app, final_model, status, cost_nusd, total_ms "
                        "FROM requests WHERE session_id = :sid ORDER BY received_at"
                    ),
                    {"sid": session_id},
                )
            )
            .mappings()
            .all()
        )
    return [{**dict(r), "cost_usd": _usd(r["cost_nusd"])} for r in rows]


def backends(gw: Gateway) -> list[dict[str, Any]]:
    """Health, queue and residency for every model on every enabled backend."""
    out: list[dict[str, Any]] = []
    for binding in gw.config.models:
        provider = gw.config.provider(binding.provider)
        if provider is None or binding.provider not in gw.adapters:
            continue
        row: dict[str, Any] = {
            "backend": binding.provider,
            "model": binding.id,
            "local": provider.local,
            "breaker": gw.breaker(binding.provider, binding.id).current_state(),
        }
        if provider.local:
            running, waiting, kv, asleep = gw.backend_load(binding.provider, binding.id)
            row.update(
                running=running,
                waiting=waiting,
                kv_usage=f"{kv:.0%}",
                residency="asleep" if asleep else "awake",
                degraded=gw.scraper.is_degraded(binding.provider),
            )
        out.append(row)
    return out
