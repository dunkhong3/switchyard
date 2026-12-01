from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from support.catalog import entry
from support.requests import request, user
from switchyard.routing.features import extract
from switchyard.routing.predictors import artifacts
from switchyard.routing.predictors.base import LabelStats
from switchyard.routing.predictors.learned import KnnPredictor, calibrate, load_predictor
from switchyard.routing.predictors.prior import PriorPredictor, stats_from_params, stats_to_params

MODELS = ["fake/a", "fake/b"]


def manifest(kind: str = "knn", **params: object) -> artifacts.Manifest:
    return artifacts.Manifest(
        name=kind,
        version="v1",
        predictor=kind,
        models=MODELS,
        embedder="hash@4",
        taxonomy_version="t",
        data_sha256="x",
        params=dict(params),
    )


def feats(vector: list[float]) -> object:
    f = extract(
        request(user("hello")),
        input_tokens={"*": 10},
        sensitivity="internal",
        emb=np.array(vector, dtype=np.float32),
    )
    return f


def prior() -> PriorPredictor:
    return PriorPredictor({m: entry(model=m, quality_prior={"default": 0.5}) for m in MODELS})


def knn(labels: list[list[float]], embeddings: list[list[float]]) -> KnnPredictor:
    arrays = {
        "embeddings": np.array(embeddings, dtype=np.float32),
        "labels": np.array(labels, dtype=np.float64),
        "cal_x": np.zeros((2, 1)),
        "cal_y": np.zeros((2, 1)),
        "cal_n": np.zeros(2, dtype=np.int64),
    }
    return KnnPredictor(
        manifest=manifest(k=4, temperature=0.05, kappa=4.0, ood_similarity=0.6),
        arrays=arrays,
        prior=prior(),
    )


def test_knn_blends_close_neighbours_with_the_prior() -> None:
    near = [[1.0, 0.0, 0.0, 0.0]] * 4
    model = knn([[1.0, 0.0]] * 4, near)
    out = model.predict(feats([1.0, 0.0, 0.0, 0.0]), MODELS)  # type: ignore[arg-type]
    # Four identical neighbours at weight 1 against a prior worth four labels.
    assert out["fake/a"].mean == pytest.approx((4 * 1.0 + 4 * 0.5) / 8)
    assert out["fake/b"].mean == pytest.approx((0 + 4 * 0.5) / 8)
    assert out["fake/a"].support == pytest.approx(4.0)
    far = model.predict(feats([0.0, 1.0, 0.0, 0.0]), MODELS)  # type: ignore[arg-type]
    # Out of distribution the prior counts double.
    assert far["fake/a"].mean == pytest.approx((4 * 1.0 + 8 * 0.5) / 12)


def test_missing_labels_embedding_or_model_fall_back_to_the_prior() -> None:
    model = knn([[float("nan"), 1.0]] * 2, [[1.0, 0, 0, 0]] * 2)
    out = model.predict(feats([1.0, 0, 0, 0]), [*MODELS, "fake/c"])  # type: ignore[arg-type]
    assert out["fake/a"] == prior().predict(feats([1.0, 0, 0, 0]), ["fake/a"])["fake/a"]  # type: ignore[arg-type]
    assert "fake/c" in out
    no_emb = extract(request(user("hi")), input_tokens={}, sensitivity="internal")
    assert model.predict(no_emb, MODELS) == prior().predict(no_emb, MODELS)


def test_calibration_maps_interpolate_and_identity_passes_through() -> None:
    arrays = {
        "cal_x": np.array([[0.2, 0.8, 0.0]]),
        "cal_y": np.array([[0.1, 0.9, 0.0]]),
        "cal_n": np.array([2]),
    }
    assert calibrate(arrays, 0, 0.5) == pytest.approx(0.5)
    assert calibrate(arrays, 0, 0.0) == pytest.approx(0.1)
    identity = {"cal_x": np.zeros((1, 1)), "cal_y": np.zeros((1, 1)), "cal_n": np.array([0])}
    assert calibrate(identity, 0, 1.7) == 1.0


def test_artifacts_round_trip_with_versions_and_promotion(tmp_path: Path) -> None:
    sha = artifacts.save(tmp_path / "knn" / "v1", manifest(), {"x": np.arange(3)})
    assert sha == artifacts.manifest_sha(tmp_path / "knn" / "v1")
    loaded, arrays = artifacts.load(tmp_path / "knn" / "v1")
    assert loaded.models == MODELS
    np.testing.assert_array_equal(arrays["x"], np.arange(3))
    assert artifacts.next_version(tmp_path, "knn") == "v2"
    assert artifacts.next_version(tmp_path, "mlp") == "v1"
    assert artifacts.resolve(tmp_path, "knn@v1") == tmp_path / "knn" / "v1"
    assert artifacts.resolve(tmp_path, "knn@v9") is None
    assert artifacts.resolve(tmp_path, "knn@live") is None
    artifacts.promote(tmp_path, "knn", "v1", reason="test")
    assert artifacts.resolve(tmp_path, "knn@live") == tmp_path / "knn" / "v1"
    artifacts.promote_router(tmp_path, "knn", "v1")
    assert json.loads((tmp_path / "promoted.json").read_text())["router"]["name"] == "knn"


def test_load_predictor_resolves_specs_and_falls_back(tmp_path: Path) -> None:
    base = prior()
    assert load_predictor(tmp_path, "live", base, "hash@4") is base
    assert load_predictor(tmp_path, "nonsense", base, "hash@4") is base
    arrays = {
        "embeddings": np.ones((1, 4), dtype=np.float32),
        "labels": np.ones((1, 2)),
        "cal_x": np.zeros((2, 1)),
        "cal_y": np.zeros((2, 1)),
        "cal_n": np.zeros(2, dtype=np.int64),
    }
    artifacts.save(
        tmp_path / "knn" / "v1",
        manifest(k=4, temperature=0.05, kappa=4.0, ood_similarity=0.6),
        arrays,
    )
    assert isinstance(load_predictor(tmp_path, "knn@v1", base, "hash@4"), KnnPredictor)
    assert load_predictor(tmp_path, "knn@v1", base, "fastembed:other") is base
    artifacts.promote_router(tmp_path, "knn", "v1")
    assert isinstance(load_predictor(tmp_path, "live", base, "hash@4"), KnnPredictor)
    stats = LabelStats()
    stats.add(model="fake/a", task="qa", family="f", label=1.0)
    params = stats_to_params(stats)
    assert stats_from_params(params).by_task == stats.by_task
    artifacts.save(tmp_path / "prior" / "v1", manifest("prior", **params), {"empty": np.zeros(0)})
    loaded = load_predictor(tmp_path, "prior@v1", base, "hash@4")
    assert isinstance(loaded, PriorPredictor)
    assert loaded.version == "v1"
    assert loaded.stats.by_task == stats.by_task
    assert base.version == "catalog"
