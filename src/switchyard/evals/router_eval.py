"""Router metrics, computed from the eval matrix without new model calls (design section 14.7).

APGR, the average performance gap recovered from RouteLLM, asks how much of
the quality gap between a weak and a strong model a router recovers as the
share of calls it sends to the strong model goes from 0 to 100%, where 1
means it always picks the right items first and about 0.5 means it picks at
random. Calibration error says whether a predicted 80% really is right 80%
of the time. The oracle sends every item to its cheapest acceptable model,
which bounds what any router can do. Every policy is simulated with the
same ranking code the gateway runs, so offline and online agree.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from switchyard.evals.stats import Interval, non_inferior, paired_bootstrap
from switchyard.routing.features import Features
from switchyard.routing.policies.simple import Scored, Serving, economy, utility
from switchyard.routing.predictors.base import QualityPredictor

F = npt.NDArray[np.float64]
SHARES = np.linspace(0.0, 1.0, 101)


def predict_matrix(
    predictor: QualityPredictor, features: Sequence[Features], models: Sequence[str]
) -> tuple[F, F]:
    q = np.zeros((len(features), len(models)))
    s = np.zeros((len(features), len(models)))
    for i, f in enumerate(features):
        found = predictor.predict(f, list(models))
        for m, model in enumerate(models):
            q[i, m], s[i, m] = found[model].mean, found[model].std
    return q, s


def pgr_curve(score: F, weak: F, strong: F) -> F:
    """Performance gap recovered as the share sent to the strong model grows, by descending score."""
    order = np.argsort(-score, kind="stable")
    n = len(score)
    q_weak, q_strong = float(weak.mean()), float(strong.mean())
    gap = q_strong - q_weak
    out = np.zeros(len(SHARES))
    for j, share in enumerate(SHARES):
        k = round(share * n)
        chosen = weak.copy()
        chosen[order[:k]] = strong[order[:k]]
        out[j] = (float(chosen.mean()) - q_weak) / gap if abs(gap) > 1e-12 else 1.0
    return out


def apgr(score: F, weak: F, strong: F) -> float:
    return float(pgr_curve(score, weak, strong).mean())


def task_ceiling(tasks: Sequence[str], weak: F, strong: F) -> float:
    """The APGR of a router that knows each task's true acceptance rates and nothing about single items.

    When every item's outcome is an independent draw at its task's rate, as
    it is for the fake models, no router can do better than this, so a
    learned router is judged against it as well as against the absolute APGR.
    """
    benefit: dict[str, float] = {}
    for task in set(tasks):
        rows = [i for i, t in enumerate(tasks) if t == task]
        benefit[task] = float(strong[rows].mean() - weak[rows].mean())
    return apgr(np.array([benefit[t] for t in tasks]), weak, strong)


def cpt(curve: F, target: float) -> float | None:
    """The smallest share of calls to the strong model that recovers `target` of the gap."""
    hit = np.nonzero(curve >= target - 1e-12)[0]
    return float(SHARES[hit[0]]) if len(hit) else None


def ece(pred: F, y: F, bins: int = 15) -> float:
    """Expected calibration error over equal-mass bins."""
    if len(pred) == 0:
        return 0.0
    order = np.argsort(pred, kind="stable")
    total = 0.0
    for chunk in np.array_split(order, min(bins, len(pred))):
        if len(chunk):
            total += (
                len(chunk) / len(pred) * abs(float(pred[chunk].mean()) - float(y[chunk].mean()))
            )
    return total


def brier(pred: F, y: F) -> float:
    return float(np.mean((pred - y) ** 2)) if len(pred) else 0.0


def route(
    q: F,
    s: F,
    est_cost: F,
    *,
    policy: str = "utility",
    lam: float = 40.0,
    floor: float = 0.85,
    z: float = 1.0,
) -> npt.NDArray[np.int64]:
    """The model index each item goes to under a policy, using the gateway's own ranking, with costs
    estimated per item and model, as the gateway estimates them per request, or one per model."""
    out = np.zeros(q.shape[0], dtype=np.int64)
    per_item = est_cost if est_cost.ndim == 2 else np.broadcast_to(est_cost, q.shape)
    for i in range(q.shape[0]):
        scored = [
            Scored(
                model=str(m),
                q=float(q[i, m]),
                q_std=float(s[i, m]),
                q_lcb=float(q[i, m] - z * s[i, m]),
                support=0.0,
                cost_usd=float(per_item[i, m]),
                latency_p90_ms=0.0,
                overshoot=0.0,
                utility=float(q[i, m] - lam * per_item[i, m]),
            )
            for m in range(q.shape[1])
        ]
        choice = (
            economy(scored, Serving(floor))
            if policy == "economy"
            else utility(scored, Serving(floor))
        )
        out[i] = int(choice.ranking[0])
    return out


@dataclass
class RouterReport:
    models: list[str]
    weak: str
    strong: str
    apgr: Interval
    cpt: dict[str, float | None]
    ece: dict[str, float]
    brier: dict[str, float]
    labels: dict[str, int]
    curve: list[tuple[float, float]] = field(default_factory=lambda: list[tuple[float, float]]())
    oracle: tuple[float, float] = (0.0, 0.0)
    ceiling: float | None = None
    singles: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict[str, tuple[float, float]]()
    )
    cost_to_reach: dict[str, float | None] = field(
        default_factory=lambda: dict[str, float | None]()
    )

    def as_dict(self) -> dict[str, Any]:
        return {
            "models": self.models,
            "weak": self.weak,
            "strong": self.strong,
            "apgr": [self.apgr.estimate, self.apgr.low, self.apgr.high],
            "cpt": self.cpt,
            "ece": self.ece,
            "brier": self.brier,
            "labels": self.labels,
            "curve": self.curve,
            "oracle": list(self.oracle),
            "apgr_task_ceiling": self.ceiling,
            "singles": {k: list(v) for k, v in self.singles.items()},
            "cost_to_reach": self.cost_to_reach,
        }


def evaluate(
    q: F,
    labels: F,
    costs: F,
    models: Sequence[str],
    *,
    est_cost: F | None = None,
    tasks: Sequence[str] | None = None,
    resamples: int = 1_000,
    seed: int = 7,
) -> RouterReport:
    """Every router metric for one predictor's predictions on held-out items."""
    full = ~np.isnan(labels).any(axis=1)
    lab, cst, pred = labels[full], np.nan_to_num(costs[full]), q[full]
    mean_cost = cst.mean(axis=0) if len(cst) else np.zeros(len(models))
    mean_q = lab.mean(axis=0) if len(lab) else np.zeros(len(models))
    weak, strong = int(np.argmin(mean_cost)), int(np.argmax(mean_q))
    if weak == strong:
        strong = int(np.argsort(-mean_q)[1]) if len(models) > 1 else weak
    score = pred[:, strong] - pred[:, weak]
    point = apgr(score, lab[:, weak], lab[:, strong]) if len(lab) else 0.0
    rng = np.random.default_rng(seed)
    draws = [
        apgr(score[idx], lab[idx, weak], lab[idx, strong])
        for idx in (
            rng.integers(0, len(lab), len(lab)) for _ in range(resamples if len(lab) else 0)
        )
    ]
    low, high = np.quantile(draws, [0.025, 0.975]) if draws else (point, point)
    curve = pgr_curve(score, lab[:, weak], lab[:, strong]) if len(lab) else np.zeros(len(SHARES))
    eces: dict[str, float] = {}
    briers: dict[str, float] = {}
    counts: dict[str, int] = {}
    for m, model in enumerate(models):
        known = ~np.isnan(labels[:, m])
        eces[model] = ece(q[known, m], labels[known, m])
        briers[model] = brier(q[known, m], labels[known, m])
        counts[model] = int(known.sum())
    estimate = (
        (est_cost[full] if est_cost.ndim == 2 else est_cost) if est_cost is not None else mean_cost
    )
    points: list[tuple[float, float]] = []
    for lam in np.geomspace(0.1, 1e5, 40):
        chosen = route(pred, np.zeros_like(pred), estimate, lam=float(lam), floor=0.0)
        rows = np.arange(len(lab))
        points.append(
            (float(cst[rows, chosen].mean()), float(lab[rows, chosen].mean()))
            if len(lab)
            else (0.0, 0.0)
        )
    best_q = float(mean_q.max()) if len(lab) else 0.0
    reach: dict[str, float | None] = {}
    for share in (0.95, 0.98, 1.0):
        ok = [c for c, qq in points if qq >= share * best_q - 1e-12]
        reach[f"{int(share * 100)}%"] = min(ok) if ok else None
    oracle = (0.0, 0.0)
    if len(lab):
        order = np.argsort(mean_cost)
        picks = np.array(
            [next((m for m in order if lab[i, m] >= 0.5), order[0]) for i in range(len(lab))]
        )
        oracle = (
            float(cst[np.arange(len(lab)), picks].mean()),
            float(lab[np.arange(len(lab)), picks].mean()),
        )
    return RouterReport(
        models=list(models),
        weak=models[weak],
        strong=models[strong],
        apgr=Interval(point, float(low), float(high)),
        cpt={f"{int(t * 100)}%": cpt(curve, t) for t in (0.5, 0.8, 0.95)},
        ece=eces,
        brier=briers,
        labels=counts,
        curve=points,
        oracle=oracle,
        singles={model: (float(mean_cost[m]), float(mean_q[m])) for m, model in enumerate(models)},
        cost_to_reach=reach,
        ceiling=task_ceiling(
            [t for t, ok in zip(tasks, full, strict=True) if ok], lab[:, weak], lab[:, strong]
        )
        if tasks is not None and len(lab)
        else None,
    )


def ladder_route(
    q: F, est_cost: F, thresholds: Mapping[int, float], floor: float
) -> npt.NDArray[np.int64]:
    """The model index each item goes to under the ladder policy."""
    per_item = est_cost if est_cost.ndim == 2 else np.broadcast_to(est_cost, q.shape)
    out = np.zeros(q.shape[0], dtype=np.int64)
    for i in range(q.shape[0]):
        order = sorted(range(q.shape[1]), key=lambda m: (per_item[i, m], m))
        hit = next((m for m in order if q[i, m] >= thresholds.get(m, floor)), None)
        out[i] = hit if hit is not None else int(np.argmax(q[i]))
    return out


def tune_ladder(
    q: F,
    labels: F,
    costs: F,
    est_cost: F,
    models: Sequence[str],
    *,
    lam: float,
    floor: float = 0.85,
) -> dict[str, float]:
    """Thresholds for the ladder that maximize quality minus lambda times cost on these items,
    one model at a time from the cheapest, over a grid from 0.5 to 0.99."""
    full = ~np.isnan(labels).any(axis=1)
    lab, cst, pred = labels[full], np.nan_to_num(costs[full]), q[full]
    est = est_cost[full] if est_cost.ndim == 2 else est_cost
    rows = np.arange(len(lab))
    order = np.argsort(np.nanmean(np.nan_to_num(costs), axis=0))
    thresholds: dict[int, float] = {}
    for m in order[:-1]:
        best, best_value = floor, -math.inf
        for tau in np.arange(0.5, 1.0, 0.01):
            trial = {**thresholds, int(m): float(tau)}
            pick = ladder_route(pred, est, trial, floor)
            value = (
                float(lab[rows, pick].mean() - lam * cst[rows, pick].mean()) if len(lab) else 0.0
            )
            if value > best_value + 1e-12:
                best, best_value = float(tau), value
        thresholds[int(m)] = round(best, 2)
    return {models[m]: tau for m, tau in thresholds.items()}


@dataclass
class Gate:
    passed: bool
    reasons: list[str]
    matched_lambda: float | None
    quality_drop_upper: float
    savings_at_app_lambda: Interval
    quality_change_at_app_lambda: Interval


def gate(
    candidate: tuple[F, F],
    live: tuple[F, F],
    labels: F,
    costs: F,
    est_cost: F,
    report: RouterReport,
    *,
    lam: float = 40.0,
    floor: float = 0.85,
    ece_max: float = 0.05,
    min_labels: int = 200,
    min_contested: int = 30,
) -> Gate:
    """The offline gates of design section 14.9 for a router that would replace live.

    It must be calibrated, rank items better than random, and match live's
    quality within one point at no higher cost somewhere on its own curve of
    lambda, which is the cost weight. That comparison only counts when at
    least `min_contested` of the items every model answered separate the
    models, because on an item that every model passes, or every model fails,
    any choice is as good as any other, so such items alone would let the
    cheapest router through. What it would save at the app's own lambda is
    reported rather than gated, because a router that knows more than live is
    expected to trade quality for cost there exactly as the app asks, and
    live, which knows nothing, cannot.
    """
    full = ~np.isnan(labels).any(axis=1)
    lab, cst = labels[full], np.nan_to_num(costs[full])
    est = est_cost[full] if est_cost.ndim == 2 else est_cost
    rows = np.arange(len(lab))
    reasons: list[str] = []
    for model, value in report.ece.items():
        if report.labels[model] >= min_labels and value > ece_max:
            reasons.append(f"ECE for {model} is {value:.3f}, above {ece_max}")
    if report.apgr.low <= 0.5:
        reasons.append(
            f"its APGR interval reaches down to {report.apgr.low:.3f}, so it may be no better than random"
        )
    if not full.any():
        # Live and the candidate can only be compared where every model has a label.
        nothing = Interval(math.nan, math.nan, math.nan)
        reasons.append(
            "no test item has a label from every model, so it cannot be compared with live"
        )
        return Gate(False, reasons, None, math.inf, nothing, nothing)
    contested = int((lab.max(axis=1) > lab.min(axis=1)).sum())
    if contested < min_contested:
        reasons.append(
            f"only {contested} of the {len(lab)} test items with a label from every model "
            f"separate the models, fewer than {min_contested}, so the comparison with live "
            "cannot show that routing keeps quality"
        )
    pick_l = route(live[0][full], live[1][full], est, lam=lam, floor=floor)
    q_l, c_l = lab[rows, pick_l], cst[rows, pick_l]
    matched: float | None = None
    upper = math.inf
    for setting in [0.0, *np.geomspace(1e-3, max(lam, 1e-3), 30).tolist()]:
        pick_c = route(candidate[0][full], candidate[1][full], est, lam=setting, floor=floor)
        q_c, c_c = lab[rows, pick_c], cst[rows, pick_c]
        ok, bound = non_inferior(q_l.tolist(), q_c.tolist(), delta=0.01, resamples=2_000)
        if ok and float(c_c.mean()) <= float(c_l.mean()) + 1e-12:
            matched, upper = setting, bound
    if matched is None:
        reasons.append(
            "no setting of lambda matches live quality within one point at no higher cost"
        )
    pick_a = route(candidate[0][full], candidate[1][full], est, lam=lam, floor=floor)
    savings = paired_bootstrap(c_l.tolist(), cst[rows, pick_a].tolist(), resamples=2_000)
    change = paired_bootstrap(lab[rows, pick_a].tolist(), q_l.tolist(), resamples=2_000)
    return Gate(not reasons, reasons, matched, float(upper), savings, change)


def summary(name: str, report: RouterReport, extra: Mapping[str, Any] | None = None) -> str:
    lines = [
        f"{name}: APGR {report.apgr.estimate:.3f} [{report.apgr.low:.3f}, {report.apgr.high:.3f}] "
        f"between {report.weak} and {report.strong}, CPT(80%) {report.cpt.get('80%')}"
        + (f", task ceiling {report.ceiling:.3f}" if report.ceiling is not None else ""),
        "ECE "
        + ", ".join(f"{m} {v:.3f} on {report.labels[m]} labels" for m, v in report.ece.items()),
    ]
    for key, value in (extra or {}).items():
        lines.append(f"{key}: {value}")
    return "\n".join(lines)
