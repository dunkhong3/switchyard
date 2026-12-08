from __future__ import annotations

from collections import Counter

import numpy as np

from support.catalog import entry
from switchyard.evals.suites import Skipped, build
from switchyard.evals.synth.families import FAMILIES, family_suite
from switchyard.routing.embed import HashEmbedder
from switchyard.training import router_train as rt


def matrix(n: int = 60) -> tuple[list[dict[str, object]], dict[tuple[str, str], object]]:
    """A tiny matrix where the weak model passes extraction and fails arithmetic."""
    items: dict[tuple[str, str], object] = {}
    cells: list[dict[str, object]] = []
    for family, weak_ok in (("synth_extract", True), ("synth_reason", False)):
        built = build(family_suite(family, n, seed=5))
        assert not isinstance(built, Skipped)
        for item in built:
            items[(family, item.id)] = item
            for model, ok in (("fake/weak", weak_ok), ("fake/strong", True)):
                cells.append(
                    {
                        "suite": family,
                        "item_id": item.id,
                        "model": model,
                        "acceptable": ok,
                        "cost_usd": 0.0 if model == "fake/weak" else 0.001,
                    }
                )
    return cells, items


def test_every_family_is_seeded_and_records_templates() -> None:
    for family in FAMILIES:
        first = build(family_suite(family, 40, seed=2))
        again = build(family_suite(family, 40, seed=2))
        assert not isinstance(first, Skipped)
        assert not isinstance(again, Skipped)
        assert [i.model_dump() for i in first] == [i.model_dump() for i in again]
        assert all(i.meta["template"].startswith(family + "/") for i in first)
        assert len(Counter(i.meta["template"] for i in first)) >= 3


def test_training_sets_split_by_template_within_each_family() -> None:
    cells, items = matrix()
    ts = rt.build_training_set(cells, items, ["fake/weak", "fake/strong"], HashEmbedder())  # type: ignore[arg-type]
    assert ts.labels.shape == (120, 2)
    splits = rt.split(ts, seed=1)
    seen = {name: {ts.templates[i] for i in rows} for name, rows in splits.items()}
    assert not seen["train"] & seen["test"]
    assert not seen["val"] & seen["test"]
    for family in ("synth_extract", "synth_reason"):
        assert any(t.startswith(family) for t in seen["test"])


def test_template_folds_test_every_template_exactly_once() -> None:
    cells, items = matrix()
    ts = rt.build_training_set(cells, items, ["fake/weak", "fake/strong"], HashEmbedder())  # type: ignore[arg-type]
    folds = rt.template_folds(ts, seed=1, folds=5)
    assert len(folds) == 5
    tested = Counter(ts.templates[i] for fold in folds for i in fold["test"])
    assert set(tested) == set(ts.templates)
    rows = Counter(int(i) for fold in folds for i in fold["test"])
    assert sorted(rows) == list(range(len(ts.templates)))
    assert set(rows.values()) == {1}
    for fold in folds:
        seen = {name: {ts.templates[i] for i in idx} for name, idx in fold.items()}
        assert not seen["train"] & seen["test"]
        assert not seen["val"] & seen["test"]
        assert not seen["train"] & seen["val"]
        assert len(fold["train"])
        assert len(fold["val"])


def test_every_kind_learns_the_planted_split() -> None:
    cells, items = matrix(80)
    ts = rt.build_training_set(cells, items, ["fake/weak", "fake/strong"], HashEmbedder())  # type: ignore[arg-type]
    splits = rt.split(ts, seed=1)
    prior = rt.prior_for(ts, splits["train"], {m: entry(model=m) for m in ts.models})
    for kind in ("knn", "logreg", "mlp", "mf"):
        predictor = rt.fit(kind, ts, splits, prior)
        weak = {t: [] for t in ("extract", "reason")}  # type: dict[str, list[float]]
        for i in splits["test"]:
            f = ts.features[i]
            weak[f.task].append(predictor.predict(f, ["fake/weak"])["fake/weak"].mean)
        assert np.mean(weak["extract"]) > 0.7 > 0.3 > np.mean(weak["reason"]), (
            kind,
            {k: np.mean(v) for k, v in weak.items()},
        )
