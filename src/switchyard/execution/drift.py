"""Drift detection, which compares the last week's traffic with the four weeks before it (design section 14.8).

The population stability index, PSI, is the sum over buckets of (a - e) ln(a / e),
where e and a are the shares of the earlier and the later traffic in each
bucket, so it is 0 when nothing moved and grows as the mix shifts. It is
taken over three things the router learned from, which are the task mix, the
distribution of input lengths in powers of two, and how requests fall among
up to 32 clusters of their routing embeddings, with the clusters fitted by
k-means on the earlier weeks. Any PSI above 0.2 raises an alert that suggests
labelling fresh traffic, because the router's training data no longer looks
like what it routes. Calibration drift is the expected calibration error,
ECE, of the predicted quality of each audited answer against the judge's
label over the last week, which raises an alert above 0.1 once at least 100
audits back it. A window with fewer than 50 requests is too small to judge
and is skipped.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sqlalchemy import text

from switchyard.core.clock import utc_iso
from switchyard.execution.feedback import REWARD
from switchyard.execution.gateway import Gateway

PSI_ALERT = 0.2
ECE_ALERT = 0.1
CLUSTERS = 32
# Requests of the smaller window for each cluster, which bounds PSI's sampling noise.
PER_CLUSTER = 20
WEEK_DAYS = 7
BASELINE_DAYS = 28
MIN_ROWS = 50
MIN_AUDITS = 100
LENGTH_BUCKETS = 21
FLOOR = 1e-4


def psi(expected: Sequence[float] | np.ndarray, actual: Sequence[float] | np.ndarray) -> float:
    """PSI between two counts or shares over the same buckets, with empty buckets floored."""
    e = np.asarray(expected, dtype=np.float64)
    a = np.asarray(actual, dtype=np.float64)
    e = np.maximum(e / e.sum() if e.sum() > 0 else e, FLOOR)
    a = np.maximum(a / a.sum() if a.sum() > 0 else a, FLOOR)
    return float(np.sum((a - e) * np.log(a / e)))


def categorical_psi(before: Sequence[str], after: Sequence[str]) -> float:
    keys = sorted(set(before) | set(after))
    b, a = Counter(before), Counter(after)
    return psi([b[k] for k in keys], [a[k] for k in keys])


def length_bucket(tokens: int) -> int:
    return min(int(math.log2(max(tokens, 1))), LENGTH_BUCKETS - 1)


def cluster_psi(before: np.ndarray, after: np.ndarray, clusters: int = CLUSTERS) -> float | None:
    """PSI of cluster occupancy, with clusters fitted on the earlier embeddings, or None if too few.

    Two samples of the same traffic still differ by about (k - 1)(1/n1 + 1/n2) in
    PSI over k buckets, so the clusters shrink until each holds about 20
    requests of the smaller window, which keeps that noise near 0.1 or below.
    """
    k = min(clusters, len(before) // PER_CLUSTER, len(after) // PER_CLUSTER)
    if k < 2:
        return None
    fitted = KMeans(n_clusters=k, n_init="auto", random_state=0).fit(before)
    return psi(
        np.bincount(fitted.predict(before), minlength=k),
        np.bincount(fitted.predict(after), minlength=k),
    )


def ece(
    predicted: Sequence[float] | np.ndarray, observed: Sequence[float] | np.ndarray, bins: int = 10
) -> float:
    """Expected calibration error, the share-weighted gap between predicted and observed quality."""
    p = np.asarray(predicted, dtype=np.float64)
    y = np.asarray(observed, dtype=np.float64)
    index = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        mask = index == b
        if mask.any():
            total += mask.mean() * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return total


async def _window(gw: Gateway, start: datetime, end: datetime) -> dict[str, Any]:
    span = {"s": utc_iso(start), "e": utc_iso(end)}
    async with gw.db.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT r.task, r.input_tokens, e.vector FROM requests r "
                    "LEFT JOIN request_embeddings e ON e.request_id = r.id "
                    "WHERE r.received_at >= :s AND r.received_at < :e AND r.status = 'ok'"
                ),
                span,
            )
        ).fetchall()
        audits = (
            await conn.execute(
                text(
                    "SELECT f.label, f.score, d.chosen_model, d.trace_json FROM feedback f "
                    "JOIN requests r ON r.id = f.request_id "
                    "JOIN decisions d ON d.request_id = f.request_id "
                    "WHERE f.source = 'judge' AND r.received_at >= :s AND r.received_at < :e"
                ),
                span,
            )
        ).fetchall()
    embeddings = [
        np.frombuffer(r.vector, dtype=np.float16).astype(np.float64) for r in rows if r.vector
    ]
    pairs: list[tuple[float, float]] = []
    for label, score, model, trace_json in audits:
        q = next(
            (
                c.get("q")
                for c in json.loads(trace_json).get("candidates", [])
                if c.get("model") == model
            ),
            None,
        )
        if q is not None:
            pairs.append((float(q), float(score) if score is not None else REWARD[str(label)]))
    return {
        "tasks": [str(r.task or "unknown") for r in rows],
        "lengths": [length_bucket(int(r.input_tokens or 0)) for r in rows],
        "embeddings": np.vstack(embeddings) if embeddings else np.empty((0, 0)),
        "audits": pairs,
    }


async def detect(gw: Gateway, now: datetime) -> dict[str, Any]:
    """This week's drift against the four weeks before it, with any alerts it raises."""
    split = now - timedelta(days=WEEK_DAYS)
    after = await _window(gw, split, now)
    before = await _window(gw, split - timedelta(days=BASELINE_DAYS), split)
    if min(len(before["tasks"]), len(after["tasks"])) < MIN_ROWS:
        return {
            "skipped": f"{len(before['tasks'])} earlier and {len(after['tasks'])} recent requests",
            "alerts": [],
        }
    found: dict[str, float | None] = {
        "task_mix": categorical_psi(before["tasks"], after["tasks"]),
        "input_length": psi(
            np.bincount(before["lengths"], minlength=LENGTH_BUCKETS),
            np.bincount(after["lengths"], minlength=LENGTH_BUCKETS),
        ),
        "embedding_clusters": cluster_psi(before["embeddings"], after["embeddings"])
        if len(before["embeddings"]) and len(after["embeddings"])
        else None,
    }
    alerts = [
        f"The {name.replace('_', ' ')} shifted, with a PSI of {value:.2f}, so fresh traffic should be labelled."
        for name, value in found.items()
        if value is not None and value > PSI_ALERT
    ]
    calibration = None
    if len(after["audits"]) >= MIN_AUDITS:
        q, y = zip(*after["audits"], strict=True)
        calibration = ece(q, y)
        if calibration > ECE_ALERT:
            alerts.append(
                f"Predicted quality is off from the judge's labels by an ECE of {calibration:.2f}."
            )
    return {
        "psi": found,
        "ece": calibration,
        "audits": len(after["audits"]),
        "requests": {"earlier": len(before["tasks"]), "recent": len(after["tasks"])},
        "alerts": alerts,
    }
