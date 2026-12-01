"""Fitting the output-length table from an eval matrix (design section 8.5)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from switchyard.cost.length_model import LengthModel, pinball


def fit_lengths(
    cells: Sequence[Mapping[str, Any]],
    *,
    test_keys: set[tuple[str, str]] | None = None,
    version: str = "v1",
) -> tuple[LengthModel, dict[str, float]]:
    """The table from every cell outside the test items, and its pinball losses on the test items."""
    test_keys = test_keys or set()
    train: dict[tuple[str, str], list[float]] = defaultdict(list)
    held: dict[tuple[str, str], list[float]] = defaultdict(list)
    for c in cells:
        tokens = c.get("output_tokens")
        if tokens is None or (isinstance(tokens, float) and tokens != tokens) or c.get("skipped"):
            continue
        bucket = held if (str(c["suite"]), str(c["item_id"])) in test_keys else train
        bucket[(str(c["model"]), str(c["task"]))].append(float(tokens))
    models = sorted({m for m, _ in train} | {m for m, _ in held})
    tasks = sorted({t for _, t in train} | {t for _, t in held})
    mean = np.zeros((len(models), len(tasks)))
    p95 = np.zeros((len(models), len(tasks)))
    counts = np.zeros((len(models), len(tasks)), dtype=np.int64)
    for (model, task), values in train.items():
        m, t = models.index(model), tasks.index(task)
        mean[m, t], p95[m, t], counts[m, t] = (
            float(np.mean(values)),
            float(np.quantile(values, 0.95)),
            len(values),
        )
    table = LengthModel(models, tasks, mean, p95, counts, version)
    ys: list[float] = []
    q50: list[float] = []
    q95: list[float] = []
    for (model, task), values in held.items():
        found = table.predict(model, task)
        if found is None:
            continue
        ys += values
        q50 += [float(found[0])] * len(values)
        q95 += [float(found[1])] * len(values)
    y = np.array(ys)
    metrics = {
        "pinball_mean": pinball(y, np.array(q50), 0.5),
        "pinball_p95": pinball(y, np.array(q95), 0.95),
        "held_out": float(len(ys)),
    }
    return table, metrics
