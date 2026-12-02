"""`switchyard policy preview`, which replays logged requests with a candidate policy (design sections 11.6 and 14.8).

Every routed request whose content was stored is decided again with the
candidate version standing in for the live one, against the gateway's
current state rather than the state at the time, which the report says. It
gives the share of decisions that change, the change in estimated cost and
in the chosen model's predicted quality, both by app and by task, and the
twenty requests whose estimated cost changed most. Nothing is sent to any
model, because the replay only decides.
"""

from __future__ import annotations

import json
import statistics
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import text

from switchyard.core.config import PolicyConfig, SwitchyardConfig
from switchyard.core.errors import GatewayError
from switchyard.core.types import CanonicalRequest
from switchyard.cost.catalog import Catalog
from switchyard.execution.gateway import Gateway, Principal
from switchyard.execution.governance import PolicyStages
from switchyard.execution.records import decompress
from switchyard.execution.routing import decide


def _chosen(trace: dict[str, Any], model: str | None) -> tuple[float | None, float | None]:
    for c in trace.get("candidates", []):
        if c.get("model") == model:
            return c.get("cost_usd"), c.get("q")
    return None, None


async def preview(
    config: SwitchyardConfig, catalog: Catalog, name: str, version: str, since_s: float
) -> dict[str, Any]:
    gw = Gateway(config, catalog, env={})
    await gw.start()
    try:
        candidate = gw.governance.registry.get(name, version)
        if candidate is None:
            raise KeyError(f"{name}@{version} is not registered")
        since = (datetime.now(UTC) - timedelta(seconds=since_s)).isoformat()
        async with gw.db.connect() as conn:
            rows = (
                await conn.execute(
                    text(
                        "SELECT r.id, r.app, r.key_id, r.task, d.chosen_model, d.trace_json, p.request_zst "
                        "FROM requests r JOIN decisions d ON d.request_id = r.id "
                        "JOIN payloads p ON p.request_id = r.id "
                        "WHERE r.received_at >= :since AND r.policy_name = :name AND p.redacted = 0"
                    ),
                    {"since": since, "name": name},
                )
            ).fetchall()
        stages = gw.governance.stages.setdefault(name, PolicyStages())
        stages.canary = None
        stages.live = (version, PolicyConfig.model_validate(candidate.config))
        changed: list[dict[str, Any]] = []
        by: dict[str, dict[str, list[float]]] = {}
        decided = 0
        for row in rows:
            req = CanonicalRequest.model_validate(decompress(row.request_zst))
            principal = Principal(key_id=str(row.key_id), app=str(row.app))
            try:
                routed = await decide(gw, req, principal, gw.app_settings(req.app))
            except GatewayError:
                continue
            if routed.decision is None:
                continue
            decided += 1
            live_trace = json.loads(row.trace_json)
            live_cost, live_q = _chosen(live_trace, row.chosen_model)
            new_cost, new_q = _chosen(routed.trace, routed.decision.model)
            delta = (new_cost or 0.0) - (live_cost or 0.0)
            for key in (f"app:{row.app}", f"task:{row.task or 'unknown'}"):
                group = by.setdefault(key, {"changed": [], "cost": [], "quality": []})
                group["changed"].append(float(routed.decision.model != row.chosen_model))
                group["cost"].append(delta)
                if new_q is not None and live_q is not None:
                    group["quality"].append(new_q - live_q)
            if routed.decision.model != row.chosen_model:
                changed.append(
                    {
                        "request_id": row.id,
                        "live": row.chosen_model,
                        "candidate": routed.decision.model,
                        "cost_delta_usd": delta,
                    }
                )
        changed.sort(key=lambda c: abs(c["cost_delta_usd"]), reverse=True)
        return {
            "policy": f"{name}@{version}",
            "requests": decided,
            "changed_share": len(changed) / decided if decided else 0.0,
            "groups": {
                key: {
                    "requests": len(g["changed"]),
                    "changed_share": statistics.mean(g["changed"]),
                    "cost_delta_usd": sum(g["cost"]),
                    "quality_delta": statistics.mean(g["quality"]) if g["quality"] else None,
                }
                for key, g in sorted(by.items())
            },
            "examples": changed[:20],
            "note": "decided against the current state of every backend, not the state when each request arrived",
        }
    finally:
        await gw.stop()
