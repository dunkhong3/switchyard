"""`switchyard policy preview`, which replays logged requests with a candidate policy (design sections 11.6 and 14.8).

Every routed request whose content was stored is decided again with the
candidate version standing in for the live one, against the gateway's
current state rather than the state at the time, which the report says. It
gives the share of decisions that change, the change in estimated cost and
in the chosen model's predicted quality, both by app and by task, and the
twenty requests whose estimated cost changed most. Where replayed requests
carry labels, it also estimates the candidate's reward with IPS,
self-normalized IPS and the doubly robust estimator, from the logged
propensities (`routing/offpolicy.py`). Nothing is sent to any model, because
the replay only decides.
"""

from __future__ import annotations

import json
import statistics
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import text

from switchyard.context.sessions import SessionStore
from switchyard.core.config import PolicyConfig, SwitchyardConfig
from switchyard.core.errors import GatewayError
from switchyard.core.types import CanonicalRequest
from switchyard.cost.catalog import Catalog
from switchyard.execution.feedback import REWARD
from switchyard.execution.gateway import Gateway, Principal
from switchyard.execution.governance import PolicyStages
from switchyard.execution.records import decompress
from switchyard.execution.routing import decide
from switchyard.routing.offpolicy import estimate_all


def _chosen(trace: dict[str, Any], model: str | None) -> tuple[float | None, float | None]:
    for c in trace.get("candidates", []):
        if c.get("model") == model:
            return c.get("cost_usd"), c.get("q")
    return None, None


# The label that counts as a request's reward when several sources labelled it,
# from the one closest to the user to the one furthest from them.
SOURCE_ORDER = ("user", "app", "verifier", "judge", "implicit")


async def labels(gw: Gateway, request_ids: list[str]) -> dict[str, float]:
    """Each labelled request's reward, which is its most trusted label's score or label value."""
    out: dict[str, tuple[int, float]] = {}
    for start in range(0, len(request_ids), 500):
        chunk = request_ids[start : start + 500]
        marks = ", ".join(f":r{i}" for i in range(len(chunk)))
        async with gw.db.connect() as conn:
            found = (
                await conn.execute(
                    text(
                        "SELECT request_id, source, label, score FROM feedback "
                        f"WHERE request_id IN ({marks})"
                    ),
                    {f"r{i}": rid for i, rid in enumerate(chunk)},
                )
            ).fetchall()
        for request_id, source, label, score in found:
            rank = SOURCE_ORDER.index(source) if source in SOURCE_ORDER else len(SOURCE_ORDER)
            value = float(score) if score is not None else REWARD.get(str(label), 0.0)
            if request_id not in out or rank < out[request_id][0]:
                out[str(request_id)] = (rank, value)
    return {k: v for k, (_, v) in out.items()}


def target_terms(trace: dict[str, Any], logged_model: str) -> tuple[float, float, float]:
    """The candidate's chance of the logged choice, and the direct model's reward for that
    choice and for the candidate's own choices, from the candidate's decision trace."""
    q = {c["model"]: float(c["q"]) for c in trace.get("candidates", []) if c.get("q") is not None}
    plan = trace.get("plan") or {}
    exploration = trace.get("exploration") or {}
    eps = float(exploration.get("epsilon", 0.0))
    if exploration.get("shares"):
        probs = {str(m): float(v) for m, v in exploration["shares"].items()}
    elif eps > 0.0 and exploration.get("pool"):
        pool = list(exploration["pool"])
        greedy = str(exploration.get("greedy"))
        probs = {m: eps / len(pool) for m in pool}
        probs[greedy] = probs.get(greedy, 0.0) + 1.0 - eps
    else:
        probs = {str(plan.get("model")): 1.0}
    q_target = sum(p * q.get(m, 0.0) for m, p in probs.items())
    return probs.get(logged_model, 0.0), q.get(logged_model, 0.0), q_target


def _offpolicy(logged: dict[str, list[float]]) -> dict[str, Any] | None:
    """IPS, self-normalized IPS and doubly robust estimates of the candidate's reward, with the
    live policy's own mean reward beside them, or None when no replayed request has a label."""
    if not logged["rewards"]:
        return None
    found = estimate_all(**logged)
    return {
        "labelled": len(logged["rewards"]),
        "live_mean_reward": statistics.mean(logged["rewards"]),
        **{name: est.as_dict() for name, est in found.items()},
    }


async def preview(
    config: SwitchyardConfig, catalog: Catalog, name: str, version: str, since_s: float
) -> dict[str, Any]:
    gw = Gateway(config, catalog, env={})
    await gw.start()
    # A replay starts without the live gateway's sessions, whose models and draws were the live
    # policy's own, so each request is decided as the first of its session would be.
    gw.sessions = SessionStore()
    try:
        candidate = gw.governance.registry.get(name, version)
        if candidate is None:
            raise KeyError(f"{name}@{version} is not registered")
        since = (datetime.now(UTC) - timedelta(seconds=since_s)).isoformat()
        async with gw.db.connect() as conn:
            rows = (
                await conn.execute(
                    text(
                        "SELECT r.id, r.app, r.key_id, r.task, r.prompt_family, d.chosen_model, "
                        "d.trace_json, d.propensity, p.request_zst "
                        "FROM requests r JOIN decisions d ON d.request_id = r.id "
                        "JOIN payloads p ON p.request_id = r.id "
                        "WHERE r.received_at >= :since AND r.policy_name = :name AND p.redacted = 0"
                    ),
                    {"since": since, "name": name},
                )
            ).fetchall()
        chosen = PolicyConfig.model_validate(candidate.config)

        def pin() -> None:
            # A replay is not traffic, so no shadow version may log a decision for it, and
            # the gateway re-reads stages every few seconds, so the candidate is pinned
            # again before each decision.
            stages = gw.governance.stages.setdefault(name, PolicyStages())
            stages.canary, stages.shadows, stages.live = None, [], (version, chosen)

        changed: list[dict[str, Any]] = []
        by: dict[str, dict[str, list[float]]] = {}
        decided = 0
        rewards = await labels(gw, [str(row.id) for row in rows])
        logged: dict[str, list[float]] = {
            "rewards": [],
            "logged_p": [],
            "target_p": [],
            "q_logged": [],
            "q_target": [],
        }
        for row in rows:
            req = CanonicalRequest.model_validate(decompress(row.request_zst))
            # As a dry run it leaves nothing behind that the live gateway would read back, and it is
            # of the role that the live gateway knew it by.
            dry = req.controls.model_copy(update={"dry_run": True, "role": row.prompt_family})
            req = req.model_copy(update={"controls": dry})
            principal = Principal(key_id=str(row.key_id), app=str(row.app))
            pin()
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
            reward = rewards.get(str(row.id))
            if reward is not None and row.chosen_model is not None:
                target_p, q_logged, q_target = target_terms(routed.trace, str(row.chosen_model))
                logged["rewards"].append(reward)
                logged["logged_p"].append(float(row.propensity or 1.0))
                logged["target_p"].append(target_p)
                logged["q_logged"].append(q_logged)
                logged["q_target"].append(q_target)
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
            "offpolicy": _offpolicy(logged),
            "note": "decided against the current state of every backend, not the state when each request arrived",
        }
    finally:
        await gw.stop()
