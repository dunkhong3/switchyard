"""Cascades measured offline on the eval matrix (design sections 7.7 and 14.7).

A two-step cascade accepts the cheap model's answer when its verifier score
reaches a threshold and otherwise pays for the strong model too, so its
quality and cost on every item follow from the matrix alone. The logprob
verifier's calibration, an isotonic map from the mean token log-probability
to the chance the answer is acceptable, is fitted per model and task on the
training items, and the threshold is tuned on them to the lowest cost
whose quality stays within a point of always using the strong model.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from switchyard.evals.stats import Interval, paired_bootstrap
from switchyard.execution.verifiers import LogprobCalibration


@dataclass(frozen=True)
class Row:
    item: tuple[str, str]
    task: str
    weak_ok: float
    strong_ok: float
    weak_cost: float
    strong_cost: float
    weak_logprob: float | None
    weak_structured_ok: bool


@dataclass
class CascadeReport:
    threshold: float
    escalation_rate: float
    quality: Interval
    cost: Interval
    strong_quality: float
    strong_cost: float
    quality_vs_strong: Interval
    cost_vs_strong: Interval


def rows_from(cells: Sequence[Mapping[str, Any]], weak: str, strong: str) -> list[Row]:
    by: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for c in cells:
        if c.get("acceptable") is None or c.get("skipped"):
            continue
        by[(str(c["suite"]), str(c["item_id"]))][str(c["model"])] = c
    out: list[Row] = []
    for key, models in sorted(by.items()):
        if weak not in models or strong not in models:
            continue
        w, s = models[weak], models[strong]
        lp = w.get("mean_logprob")
        outputs = str(w.get("outputs") or "")
        out.append(
            Row(
                item=key,
                task=str(w.get("task")),
                weak_ok=float(bool(w["acceptable"])),
                strong_ok=float(bool(s["acceptable"])),
                weak_cost=float(w.get("cost_usd") or 0.0),
                strong_cost=float(s.get("cost_usd") or 0.0),
                weak_logprob=None
                if lp is None or (isinstance(lp, float) and math.isnan(lp))
                else float(lp),
                weak_structured_ok='"valid": false' not in outputs,
            )
        )
    return out


def fit_calibration(rows: Sequence[Row], model: str) -> LogprobCalibration:
    """Isotonic maps per task, and one over every task for tasks with too few rows."""
    from sklearn.isotonic import IsotonicRegression

    maps: dict[str, tuple[list[float], list[float]]] = {}
    groups: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        if r.weak_logprob is not None:
            groups[r.task].append(r)
            groups["*"].append(r)
    for task, chosen in groups.items():
        if len(chosen) < 20 or len({r.weak_ok for r in chosen}) < 2:
            continue
        x = np.array([r.weak_logprob for r in chosen], dtype=float)
        y = np.array([r.weak_ok for r in chosen], dtype=float)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(x, y)
        maps[f"{model}/{task}"] = (
            list(map(float, iso.X_thresholds_)),
            list(map(float, iso.y_thresholds_)),
        )
    return LogprobCalibration(maps)


def scores(rows: Sequence[Row], model: str, calibration: LogprobCalibration) -> np.ndarray:
    """The cheap step's verifier score per row, zero when its structure failed."""
    return np.array(
        [
            0.0
            if not r.weak_structured_ok
            else (
                calibration.probability(model, r.task, r.weak_logprob)
                if r.weak_logprob is not None
                else 1.0
            )
            for r in rows
        ]
    )


def simulate(
    rows: Sequence[Row], score: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """Per-row quality and cost of the cascade at a threshold, paying for both steps on escalation."""
    accept = score >= threshold
    quality = np.where(accept, [r.weak_ok for r in rows], [r.strong_ok for r in rows])
    cost = np.array([r.weak_cost for r in rows]) + np.where(
        accept, 0.0, [r.strong_cost for r in rows]
    )
    return quality.astype(float), cost


def tune(rows: Sequence[Row], score: np.ndarray, *, margin: float = 0.01) -> float:
    """The threshold with the lowest cost whose quality is within `margin` of always using the strong model."""
    strong = float(np.mean([r.strong_ok for r in rows])) if rows else 0.0
    best, best_cost = 1.01, math.inf
    for t in np.arange(0.0, 1.0001, 0.01):
        q, c = simulate(rows, score, float(t))
        if q.mean() >= strong - margin and c.mean() < best_cost - 1e-15:
            best, best_cost = float(t), float(c.mean())
    return best


def evaluate(rows: Sequence[Row], score: np.ndarray, threshold: float) -> CascadeReport:
    q, c = simulate(rows, score, threshold)
    strong_q = np.array([r.strong_ok for r in rows])
    strong_c = np.array([r.strong_cost for r in rows])

    def interval(values: np.ndarray) -> Interval:
        return paired_bootstrap(values.tolist(), np.zeros(len(values)).tolist(), resamples=2_000)

    return CascadeReport(
        threshold=threshold,
        escalation_rate=float(np.mean(score < threshold)),
        quality=interval(q),
        cost=interval(c),
        strong_quality=float(strong_q.mean()),
        strong_cost=float(strong_c.mean()),
        quality_vs_strong=paired_bootstrap(q.tolist(), strong_q.tolist(), resamples=2_000),
        cost_vs_strong=paired_bootstrap(c.tolist(), strong_c.tolist(), resamples=2_000),
    )
