"""Finding a past request's summary, from memory while it is recent and from the ledger after that."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select

from switchyard.cost.money import format_usd
from switchyard.execution.gateway import Gateway
from switchyard.telemetry.ledger.schema import attempts, requests


def _usd(value: Any) -> str | None:
    return format_usd(int(value)) if value is not None else None


async def request_summary(gw: Gateway, request_id: str) -> dict[str, Any] | None:
    recent = gw.recent.get(request_id)
    if recent is not None:
        return recent
    async with gw.db.connect() as conn:
        row = (
            (await conn.execute(select(requests).where(requests.c.id == request_id)))
            .mappings()
            .first()
        )
        if row is None:
            return None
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
    usage = None
    if row["input_tokens"] is not None:
        usage = {
            "input_tokens": row["input_tokens"],
            "cached_input_tokens": row["cached_input_tokens"],
            "cache_write_tokens": row["cache_write_tokens"],
            "output_tokens": row["output_tokens"],
            "reasoning_tokens": row["reasoning_tokens"],
            "estimated": bool(row["usage_estimated"]),
        }
    return {
        "id": row["id"],
        "object": "switchyard.request",
        "key_id": row["key_id"],
        "app": row["app"],
        "inbound": row["inbound"],
        "requested_model": row["requested_model"],
        "final_model": row["final_model"],
        "status": row["status"],
        "http_status": row["http_status"],
        "error_code": row["error_code"],
        "stream": bool(row["stream"]),
        "usage": usage,
        "cost_usd": _usd(row["cost_nusd"]),
        "cost_breakdown": {
            "estimated_usd": _usd(row["est_cost_nusd"]),
            "cache_savings_usd": _usd(row["cache_savings_nusd"]),
        },
        "timings": {
            "ttft_ms": row["ttft_ms"],
            "total_ms": row["total_ms"],
            "overhead_ms": (row["overhead_us"] or 0) / 1000.0,
        },
        "attempts": [
            {
                "n": a["n"],
                "backend_id": a["backend_id"],
                "model": a["model"],
                "status": a["status"],
                "error_class": a["error_class"],
                "ttft_ms": a["ttft_ms"],
                "total_ms": a["total_ms"],
                "cost_usd": _usd(a["cost_nusd"]),
                "gpu_seconds": a["gpu_seconds"],
            }
            for a in tries
        ],
    }
