"""Nightly learning, which refits each bandit's posterior and drafts it for promotion (design sections 7.9 and 14.8).

For every bandit policy the job reads the last 28 days of answered requests
that the policy routed and that carry a label, and rebuilds each one's
features from its decision trace and stored routing embedding. It fits up to
64 principal components on those embeddings, and then a fresh posterior on
the residual of each reward after the base policy's utility, where the
reward is the label minus lambda times the request's cost. The posterior is
saved as a new version, and a draft of the policy names it.

The policy preview then replays the same window under the draft, which only
decides and calls no model, and its off-policy estimates become the draft's
offline gate report. The draft passes when the lower end of its doubly
robust interval is within one point of the live policy's mean reward, and a
passing draft moves to shadow, after which canary and promotion follow the
lifecycle of design section 11.6. Too few labelled requests skip the policy
for the night, because a posterior fitted on a handful of rows would only
add noise.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sqlalchemy import text

from switchyard.core.clock import utc_iso
from switchyard.execution.gateway import Gateway
from switchyard.execution.preview import labels, preview
from switchyard.routing.bandit import PCA_COMPONENTS, LinTS
from switchyard.routing.virtual import all_policies

WINDOW_DAYS = 28
MIN_ROWS = 50
# Embeddings needed before a projection is fitted, below which the bandit uses no embedding.
MIN_EMBEDDINGS = 20
QUALITY_MARGIN = 0.01
ACTOR = "system:nightly"


async def training_rows(gw: Gateway, policy: str, since: datetime) -> list[dict[str, Any]]:
    """The labelled, answered requests a policy routed since a moment, with their traces."""
    async with gw.db.connect() as conn:
        found = (
            await conn.execute(
                text(
                    "SELECT r.id, r.cost_nusd, d.chosen_model, d.trace_json, e.vector "
                    "FROM requests r JOIN decisions d ON d.request_id = r.id "
                    "LEFT JOIN request_embeddings e ON e.request_id = r.id "
                    "WHERE r.received_at >= :since AND r.policy_name = :name "
                    "AND r.status = 'ok' AND d.chosen_model IS NOT NULL"
                ),
                {"since": utc_iso(since), "name": policy},
            )
        ).fetchall()
    rewards = await labels(gw, [str(r.id) for r in found])
    rows: list[dict[str, Any]] = []
    for r in found:
        if str(r.id) not in rewards:
            continue
        rows.append(
            {
                "id": str(r.id),
                "model": str(r.chosen_model),
                "label": rewards[str(r.id)],
                "cost_usd": (r.cost_nusd or 0) / 1e9,
                "trace": json.loads(r.trace_json),
                "embedding": None
                if r.vector is None
                else np.frombuffer(r.vector, dtype=np.float16).astype(np.float64),
            }
        )
    return rows


def fit(rows: list[dict[str, Any]], version: str) -> LinTS:
    """A fresh posterior over the rows, with a projection fitted on their embeddings first."""
    embeddings = [r["embedding"] for r in rows if r["embedding"] is not None]
    components = 0
    mean: np.ndarray | None = None
    basis: np.ndarray | None = None
    if len(embeddings) >= MIN_EMBEDDINGS:
        stacked = np.vstack(embeddings)
        components = min(PCA_COMPONENTS, stacked.shape[0] - 1, stacked.shape[1])
        pca = PCA(n_components=components, random_state=0).fit(stacked)
        mean, basis = pca.mean_, pca.components_
    model = LinTS.empty(version, components=components)
    model.pca_mean, model.pca_components = mean, basis
    batch: list[tuple[str, np.ndarray, float]] = []
    for row in rows:
        trace = row["trace"]
        feats = trace.get("features") or {}
        utility = {
            c["model"]: float(c["utility"])
            for c in trace.get("candidates", [])
            if c.get("utility") is not None
        }
        if row["model"] not in utility:
            continue
        lam = float((trace.get("snapshot") or {}).get("lambda", 0.0))
        x = model.features(
            str(feats.get("task", "other")),
            max((feats.get("input_tokens") or {}).values(), default=0),
            int(feats.get("max_output_tokens") or 0),
            row["embedding"],
        )
        reward = row["label"] - lam * row["cost_usd"]
        batch.append((row["model"], x, reward - utility[row["model"]]))
    model.update(batch)
    return model


async def learn(gw: Gateway, now: datetime) -> list[dict[str, Any]]:
    """Refit and draft every bandit policy, and say what happened to each."""
    out: list[dict[str, Any]] = []
    root = Path(gw.config.router.artifacts_dir) / "lin_ts"
    since = now - timedelta(days=WINDOW_DAYS)
    for name, policy in sorted(all_policies(gw.config.policies).items()):
        if policy.type != "bandit":
            continue
        rows = await training_rows(gw, name, since)
        if len(rows) < MIN_ROWS:
            out.append({"policy": name, "skipped": f"{len(rows)} labelled requests"})
            continue
        digest = hashlib.sha256("".join(sorted(r["id"] for r in rows)).encode()).hexdigest()
        version = f"{now:%Y%m%d}-{digest[:7]}"
        model = fit(rows, version)
        model.save(root / name)
        registry = gw.governance.registry
        live = registry.live(name)
        base = live.config if live is not None else policy.model_dump(by_alias=True, mode="json")
        draft = registry.register(name, {**base, "posterior": version}, ACTOR)
        report = await preview(gw.config, gw.catalog, name, draft.version, WINDOW_DAYS * 86_400.0)
        found = report.get("offpolicy")
        passed = bool(
            found is not None and found["dr"]["low"] >= found["live_mean_reward"] - QUALITY_MARGIN
        )
        registry.add_report(
            name,
            draft.version,
            "offline",
            {"passed": passed, "kind": "offpolicy", "posterior": version, "estimates": found},
            ACTOR,
        )
        if passed:
            registry.shadow(name, draft.version, ACTOR)
        out.append(
            {
                "policy": name,
                "version": draft.version,
                "posterior": version,
                "rows": len(rows),
                "passed": passed,
            }
        )
    return out
