"""Training the learned quality predictors from an eval matrix (design sections 7.5 and 14.11).

The matrix says, for each item and model, whether the answer was acceptable.
Each item is rebuilt from its suite, turned into the same features the
gateway computes for a live request, and embedded with the gateway's own
embedder, so a predictor trained here reads exactly what it will see in
production. Items are split by template, so the validation and test items
use phrasings training never saw. Every predictor is calibrated with an
isotonic regression, which is a non-decreasing step function fitted to the
validation labels, and is then saved as a numpy-only artifact.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from switchyard.context.tokenizers import HeuristicCounter
from switchyard.core.types import CanonicalRequest
from switchyard.cost.catalog import CatalogEntry
from switchyard.evals.suites import Item
from switchyard.providers.translate.openai_chat import parse_request
from switchyard.routing.embed import Embedder
from switchyard.routing.features import Features, extract, routing_text, structure
from switchyard.routing.predictors import artifacts
from switchyard.routing.predictors.base import LabelStats, QualityPredictor
from switchyard.routing.predictors.learned import CLASSES, Encoder, Learned, sigmoid
from switchyard.routing.predictors.prior import PriorPredictor
from switchyard.routing.tasks import TAXONOMY_VERSION

F = npt.NDArray[np.float64]
COUNTER = HeuristicCounter()
EPOCH = datetime(2026, 1, 1, tzinfo=UTC)


def request_for(item: Item) -> CanonicalRequest:
    body: dict[str, Any] = {"model": "switchyard/auto", "messages": item.messages}
    if item.tools:
        body["tools"] = item.tools
    if item.response_format:
        body["response_format"] = item.response_format
    return parse_request(body, request_id=item.id, received_at=EPOCH, app="eval", key_id="train")


@dataclass
class TrainingSet:
    keys: list[tuple[str, str]]
    items: list[Item]
    features: list[Features]
    templates: list[str]
    labels: F
    costs: F
    models: list[str]
    embedder: str
    emb: npt.NDArray[np.float32]

    @property
    def tasks(self) -> list[str]:
        return [f.task for f in self.features]

    def count(self, idx: npt.NDArray[np.int64], model: str) -> int:
        return int((~np.isnan(self.labels[idx, self.models.index(model)])).sum())


def build_training_set(
    cells: Sequence[Mapping[str, Any]],
    items: Mapping[tuple[str, str], Item],
    models: Sequence[str],
    embedder: Embedder,
) -> TrainingSet:
    """One row per item that has a label for at least one model, with labels averaged over repeats."""
    sums: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    costs: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for c in cells:
        ok = c.get("acceptable")
        if ok is None or (isinstance(ok, float) and ok != ok):
            continue
        key = (str(c["suite"]), str(c["item_id"]), str(c["model"]))
        sums[key].append(1.0 if bool(ok) else 0.0)
        costs[key].append(float(c.get("cost_usd") or 0.0))
    keys = sorted({(s, i) for (s, i, m) in sums if (s, i) in items and m in models})
    labels = np.full((len(keys), len(models)), np.nan)
    cost = np.full((len(keys), len(models)), np.nan)
    for row, (suite, item_id) in enumerate(keys):
        for col, model in enumerate(models):
            found = sums.get((suite, item_id, model))
            if found:
                labels[row, col] = float(np.mean(found))
                cost[row, col] = float(np.mean(costs[(suite, item_id, model)]))
    feats: list[Features] = []
    texts: list[str] = []
    for suite, item_id in keys:
        item = items[(suite, item_id)]
        req = request_for(item)
        tokens = COUNTER.count_request(req)
        f = extract(req, input_tokens={"*": tokens}, sensitivity="internal")
        feats.append(replace(f, task=item.task or "other", task_conf=1.0, task_source="hint"))
        texts.append(routing_text(req))
    emb = embedder.embed(texts) if texts else np.zeros((0, embedder.dim), dtype=np.float32)
    feats = [replace(f, emb=emb[i]) for i, f in enumerate(feats)]
    templates = [str(items[k].meta.get("template") or f"{k[0]}/{k[1]}") for k in keys]
    return TrainingSet(
        keys,
        [items[k] for k in keys],
        feats,
        templates,
        labels,
        cost,
        list(models),
        embedder.name,
        emb,
    )


def split(
    ts: TrainingSet, *, seed: int = 7, test: float = 0.2, val: float = 0.15
) -> dict[str, npt.NDArray[np.int64]]:
    """Train, validation and test rows that never share a template, with each family's
    templates divided on their own so every family appears in every split."""
    by_family: dict[str, list[str]] = defaultdict(list)
    for name in sorted(set(ts.templates)):
        by_family[name.split("/")[0]].append(name)
    rng = random.Random(seed)
    test_t: set[str] = set()
    val_t: set[str] = set()
    for family in sorted(by_family):
        names = by_family[family]
        rng.shuffle(names)
        if len(names) < 3:
            continue
        n_test = max(1, round(len(names) * test))
        n_val = max(1, round(len(names) * val))
        test_t.update(names[:n_test])
        val_t.update(names[n_test : n_test + n_val])
    rows: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for i, t in enumerate(ts.templates):
        rows["test" if t in test_t else "val" if t in val_t else "train"].append(i)
    return {k: np.array(v, dtype=np.int64) for k, v in rows.items()}


def template_folds(
    ts: TrainingSet, *, seed: int = 7, folds: int = 5, val: float = 0.15
) -> list[dict[str, npt.NDArray[np.int64]]]:
    """Splits in which each family's templates take turns as the test set, so every template is tested once.

    Each family's templates are shuffled and dealt round the folds, and within
    a fold a share of the templates left over calibrates, as in `split`, so no
    template is ever in two parts of one fold.
    """
    by_family: dict[str, list[str]] = defaultdict(list)
    for name in sorted(set(ts.templates)):
        by_family[name.split("/")[0]].append(name)
    rng = random.Random(seed)
    for family in sorted(by_family):
        rng.shuffle(by_family[family])
    out: list[dict[str, npt.NDArray[np.int64]]] = []
    for fold in range(folds):
        test_t: set[str] = set()
        val_t: set[str] = set()
        for names in by_family.values():
            tested = [n for i, n in enumerate(names) if i % folds == fold]
            rest = [n for n in names if n not in tested]
            test_t.update(tested)
            if len(rest) >= 2:
                val_t.update(rest[: max(1, round(len(names) * val))])
        rows: dict[str, list[int]] = {"train": [], "val": [], "test": []}
        for i, t in enumerate(ts.templates):
            rows["test" if t in test_t else "val" if t in val_t else "train"].append(i)
        out.append({k: np.array(v, dtype=np.int64) for k, v in rows.items()})
    return out


def prior_for(
    ts: TrainingSet, idx: npt.NDArray[np.int64], entries: Mapping[str, CatalogEntry]
) -> PriorPredictor:
    stats = LabelStats()
    for i in idx:
        f = ts.features[i]
        for m, model in enumerate(ts.models):
            y = ts.labels[i, m]
            if not math.isnan(y):
                stats.add(model=model, task=f.task, family=f.prompt_family, label=float(y))
    return PriorPredictor(entries, stats)


def _standardized(rows: F) -> tuple[F, F]:
    std = rows.std(axis=0)
    std[std == 0] = 1.0
    return rows.mean(axis=0), std


def fit_encoder(
    ts: TrainingSet, idx: npt.NDArray[np.int64], components: int = 64, shaped: bool = False
) -> Encoder:
    """The PCA of the embeddings and the scales of the lexical features, and of the request's
    structure too when `shaped`, fitted on the training rows."""
    emb = ts.emb[idx].astype(np.float64)
    mean = emb.mean(axis=0)
    _, _, vt = np.linalg.svd(emb - mean, full_matrices=False)
    k = max(1, min(components, vt.shape[0]))
    lex_mean, lex_std = _standardized(
        np.array([ts.features[i].lexical for i in idx], dtype=np.float64)
    )
    struct_mean = struct_std = None
    if shaped:
        rows = np.array([structure(ts.features[i]) for i in idx], dtype=np.float64)
        struct_mean, struct_std = _standardized(rows)
    return Encoder(
        pca_mean=mean,
        pca_components=vt[:k],
        lex_mean=lex_mean,
        lex_std=lex_std,
        struct_mean=struct_mean,
        struct_std=struct_std,
    )


def encode(enc: Encoder, ts: TrainingSet, idx: npt.NDArray[np.int64]) -> F:
    return np.array(
        [
            enc.encode_parts(
                ts.emb[i],
                ts.features[i].lexical,
                ts.features[i].task,
                max(ts.features[i].input_tokens.values()),
                structure(ts.features[i]),
            )
            for i in idx
        ]
    )


def _identity(models: int) -> artifacts.Arrays:
    return {
        "cal_x": np.zeros((models, 1)),
        "cal_y": np.zeros((models, 1)),
        "cal_n": np.zeros(models, dtype=np.int64),
    }


def fit_calibration(raw: list[F], ys: list[F]) -> artifacts.Arrays:
    """An isotonic map per model, padded into rectangular arrays so the artifact stays plain numpy."""
    from sklearn.isotonic import IsotonicRegression

    maps: list[tuple[F, F]] = []
    for r, y in zip(raw, ys, strict=True):
        if len(r) < 10 or len(set(y.round(6))) < 2:
            maps.append((np.zeros(0), np.zeros(0)))
            continue
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(r, y)
        maps.append(
            (
                np.asarray(iso.X_thresholds_, dtype=np.float64),
                np.asarray(iso.y_thresholds_, dtype=np.float64),
            )
        )
    width = max(1, max(len(x) for x, _ in maps))
    cal_x = np.zeros((len(maps), width))
    cal_y = np.zeros((len(maps), width))
    cal_n = np.zeros(len(maps), dtype=np.int64)
    for m, (x, y) in enumerate(maps):
        cal_x[m, : len(x)], cal_y[m, : len(y)], cal_n[m] = x, y, len(x)
    return {"cal_x": cal_x, "cal_y": cal_y, "cal_n": cal_n}


def _adam(params: list[F], grads: list[F], state: dict[str, Any], lr: float) -> None:
    state["t"] = state.get("t", 0) + 1
    t = state["t"]
    for i, (p, g) in enumerate(zip(params, grads, strict=True)):
        m = state.setdefault(f"m{i}", np.zeros_like(p))
        v = state.setdefault(f"v{i}", np.zeros_like(p))
        m[...] = 0.9 * m + 0.1 * g
        v[...] = 0.999 * v + 0.001 * g * g
        p -= lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)


def train_knn(
    ts: TrainingSet, idx: npt.NDArray[np.int64], params: Mapping[str, Any]
) -> artifacts.Arrays:
    return {
        "embeddings": ts.emb[idx].astype(np.float32),
        "labels": ts.labels[idx].astype(np.float64),
    }


def train_logreg(x: F, y: F, l2: float = 1.0) -> artifacts.Arrays:
    from sklearn.linear_model import LogisticRegression

    models = y.shape[1]
    weights = np.zeros((models, x.shape[1]))
    bias = np.zeros(models)
    for m in range(models):
        known = ~np.isnan(y[:, m])
        ym = y[known, m]
        if known.sum() == 0:
            continue
        if len(set((ym >= 0.5).tolist())) < 2:
            p = float(np.clip(ym.mean(), 0.01, 0.99))
            bias[m] = math.log(p / (1 - p))
            continue
        # Fractional labels from repeats become two weighted rows, one per outcome.
        xx = np.vstack([x[known], x[known]])
        yy = np.concatenate([np.ones(len(ym)), np.zeros(len(ym))])
        ww = np.concatenate([ym, 1 - ym])
        fit = LogisticRegression(C=l2, max_iter=2000).fit(xx, yy, sample_weight=ww + 1e-9)
        weights[m], bias[m] = fit.coef_[0], fit.intercept_[0]
    return {"weights": weights, "bias": bias}


def train_mlp(
    x: F,
    y: F,
    *,
    hidden: int = 64,
    epochs: int = 400,
    lr: float = 0.01,
    l2: float = 1e-4,
    seed: int = 7,
) -> artifacts.Arrays:
    """A shared trunk with one sigmoid head per model, trained only on the labels each item has."""
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0, 1 / math.sqrt(x.shape[1]), (x.shape[1], hidden))
    b1 = np.zeros(hidden)
    w2 = rng.normal(0, 1 / math.sqrt(hidden), (hidden, y.shape[1]))
    b2 = np.zeros(y.shape[1])
    mask = ~np.isnan(y)
    target = np.nan_to_num(y)
    count = max(1, int(mask.sum()))
    state: dict[str, Any] = {}
    for _ in range(epochs):
        h_pre = x @ w1 + b1
        h = np.maximum(0.0, h_pre)
        p = sigmoid(h @ w2 + b2)
        d_out = (p - target) * mask / count
        g_w2 = h.T @ d_out + l2 * w2
        g_b2 = d_out.sum(axis=0)
        d_h = (d_out @ w2.T) * (h_pre > 0)
        g_w1 = x.T @ d_h + l2 * w1
        g_b1 = d_h.sum(axis=0)
        _adam([w1, b1, w2, b2], [g_w1, g_b1, g_w2, g_b2], state, lr)
    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2}


def train_mf(
    x: F,
    y: F,
    *,
    rank: int = 16,
    epochs: int = 400,
    lr: float = 0.01,
    l2: float = 1e-4,
    seed: int = 7,
) -> artifacts.Arrays:
    """RouteLLM's matrix factorization, s(x, m) = w . (v_m * (P x + b)) plus a bias per model."""
    rng = np.random.default_rng(seed)
    proj = rng.normal(0, 1 / math.sqrt(x.shape[1]), (rank, x.shape[1]))
    proj_bias = np.zeros(rank)
    model_vec = rng.normal(0, 0.1, (y.shape[1], rank)) + 1.0
    head = rng.normal(0, 0.1, rank)
    model_bias = np.zeros(y.shape[1])
    mask = ~np.isnan(y)
    target = np.nan_to_num(y)
    count = max(1, int(mask.sum()))
    state: dict[str, Any] = {}
    for _ in range(epochs):
        z = x @ proj.T + proj_bias
        inner = z[:, None, :] * model_vec[None, :, :]
        p = sigmoid(inner @ head + model_bias)
        d = (p - target) * mask / count
        g_head = np.einsum("nm,nmr->r", d, inner) + l2 * head
        g_bias = d.sum(axis=0)
        g_vec = np.einsum("nm,nr->mr", d, z) * head + l2 * model_vec
        d_z = np.einsum("nm,mr->nr", d, model_vec) * head
        g_proj = d_z.T @ x + l2 * proj
        g_pb = d_z.sum(axis=0)
        _adam(
            [proj, proj_bias, model_vec, head, model_bias],
            [g_proj, g_pb, g_vec, g_head, g_bias],
            state,
            lr,
        )
    return {
        "proj": proj,
        "proj_bias": proj_bias,
        "model_vec": model_vec,
        "head": head,
        "model_bias": model_bias,
    }


KNN_DEFAULTS = {"k": 32, "temperature": 0.05, "kappa": 4.0, "ood_similarity": 0.6}


def fit(
    kind: str,
    ts: TrainingSet,
    splits: Mapping[str, npt.NDArray[np.int64]],
    prior: QualityPredictor,
    *,
    params: Mapping[str, Any] | None = None,
    version: str = "v0",
) -> Learned:
    """Train one kind of predictor on the training rows and calibrate it on the validation rows."""
    train, val = splits["train"], splits["val"]
    chosen: dict[str, Any] = dict(KNN_DEFAULTS) if kind == "knn" else {}
    chosen.update(params or {})
    support = np.array([ts.count(train, m) for m in ts.models], dtype=np.float64)
    if kind == "knn":
        arrays = train_knn(ts, train, chosen)
    else:
        enc = fit_encoder(ts, train, shaped=bool(chosen.get("structure")))
        x = encode(enc, ts, train)
        y = ts.labels[train]
        trained = {"logreg": train_logreg, "mlp": train_mlp, "mf": train_mf}[kind](x, y)
        arrays = {**enc.arrays(), **trained, "support": support}
    manifest = artifacts.Manifest(
        name=kind,
        version=version,
        predictor=kind,
        models=list(ts.models),
        embedder=ts.embedder,
        taxonomy_version=TAXONOMY_VERSION,
        data_sha256=data_hash(ts),
        params=chosen,
    )
    uncalibrated = CLASSES[kind](
        manifest=manifest, arrays={**arrays, **_identity(len(ts.models))}, prior=prior
    )
    raws: list[F] = []
    ys: list[F] = []
    for m, model in enumerate(ts.models):
        rows = [i for i in val if not math.isnan(ts.labels[i, m])]
        found = [uncalibrated.raw(ts.features[i], m) for i in rows]
        keep = [(r[0], ts.labels[i, m]) for r, i in zip(found, rows, strict=True) if r is not None]
        raws.append(np.array([k[0] for k in keep], dtype=np.float64))
        ys.append(np.array([k[1] for k in keep], dtype=np.float64))
        del model
    calibration = fit_calibration(raws, ys)
    return CLASSES[kind](manifest=manifest, arrays={**arrays, **calibration}, prior=prior)


def raw_scores(predictor: Learned, ts: TrainingSet, rows: npt.NDArray[np.int64]) -> F:
    """Each row's uncalibrated score for every model, or NaN where the predictor falls back."""
    out = np.full((len(rows), len(ts.models)), np.nan)
    for r, i in enumerate(rows):
        for m in range(len(ts.models)):
            found = predictor.raw(ts.features[i], m)
            if found is not None:
                out[r, m] = found[0]
    return out


def calibration_from(raw: F, labels: F) -> artifacts.Arrays:
    """An isotonic map per model fitted on the rows that have both a score and a label."""
    raws: list[F] = []
    ys: list[F] = []
    for m in range(raw.shape[1]):
        keep = ~np.isnan(raw[:, m]) & ~np.isnan(labels[:, m])
        raws.append(raw[keep, m])
        ys.append(labels[keep, m])
    return fit_calibration(raws, ys)


def recalibrate(predictor: Learned, calibration: artifacts.Arrays) -> Learned:
    """The same predictor with other isotonic maps, such as ones fitted on unseen templates."""
    return replace(predictor, arrays={**predictor.arrays, **calibration})


def data_hash(ts: TrainingSet) -> str:
    import hashlib

    digest = hashlib.sha256()
    digest.update(repr(ts.keys).encode())
    digest.update(np.nan_to_num(ts.labels, nan=-1.0).tobytes())
    return digest.hexdigest()


def save_predictor(root: Path, predictor: Learned, metrics: Mapping[str, Any]) -> str:
    """Write a trained predictor as the next version of its name and return that version."""
    version = artifacts.next_version(root, predictor.manifest.name)
    manifest = replace(predictor.manifest, version=version, metrics=dict(metrics))
    artifacts.save(root / manifest.name / version, manifest, predictor.arrays)
    predictor.manifest = manifest
    return version


def save_prior(root: Path, prior: PriorPredictor, metrics: Mapping[str, Any], embedder: str) -> str:
    """Write a prior trained on labels as an artifact, whose labels travel in its manifest."""
    from switchyard.routing.predictors.prior import stats_to_params

    version = artifacts.next_version(root, "prior")
    manifest = artifacts.Manifest(
        name="prior",
        version=version,
        predictor="prior",
        models=sorted(prior.stats.by_model),
        embedder=embedder,
        taxonomy_version=TAXONOMY_VERSION,
        data_sha256="",
        params=stats_to_params(prior.stats),
        metrics=dict(metrics),
    )
    artifacts.save(root / "prior" / version, manifest, {"empty": np.zeros(0)})
    return version
