from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from switchyard.cost.length_model import LengthModel, pinball
from switchyard.training.length_train import fit_lengths


def cells() -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for i in range(40):
        out.append(
            {"suite": "s", "item_id": f"i{i}", "model": "m", "task": "qa", "output_tokens": 100 + i}
        )
    out.append({"suite": "s", "item_id": "x", "model": "m", "task": "qa", "output_tokens": None})
    out.append(
        {"suite": "s", "item_id": "y", "model": "m", "task": "qa", "output_tokens": float("nan")}
    )
    out.append(
        {
            "suite": "s",
            "item_id": "z",
            "model": "m",
            "task": "qa",
            "output_tokens": 5,
            "skipped": "spend refused",
        }
    )
    return out


def test_the_table_predicts_mean_and_p95_clamped_to_the_limit(tmp_path: Path) -> None:
    table, metrics = fit_lengths(cells(), test_keys={("s", "i39"), ("s", "i38")})
    mean, p95 = table.predict("m", "qa") or (0, 0)
    assert mean == round(np.mean([100 + i for i in range(38)]))
    assert p95 >= mean
    assert table.predict("m", "qa", max_output_tokens=50) == (50, 50)
    assert table.predict("m", "code") is None
    assert table.predict("other", "qa") is None
    assert metrics["held_out"] == 2.0
    table.save(tmp_path / "v1", metrics)
    loaded = LengthModel.load(tmp_path / "v1")
    assert loaded.predict("m", "qa") == table.predict("m", "qa")
    assert loaded.version == "v1"


def test_a_pair_without_data_predicts_nothing() -> None:
    table = LengthModel(
        ["m"], ["qa", "code"], np.zeros((1, 2)), np.zeros((1, 2)), np.array([[3, 0]])
    )
    assert table.predict("m", "code") is None
    empty, metrics = fit_lengths([])
    assert empty.models == []
    assert metrics["held_out"] == 0.0


def test_pinball_loss_is_the_quantile_loss() -> None:
    y = np.array([10.0, 20.0])
    assert pinball(y, np.array([15.0, 15.0]), 0.5) == pytest.approx(2.5)
    assert pinball(y, np.array([20.0, 20.0]), 0.95) == pytest.approx(0.25)
    assert pinball(np.array([]), np.array([]), 0.5) == 0.0
