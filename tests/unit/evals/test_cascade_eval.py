from __future__ import annotations

import numpy as np

from switchyard.evals import cascade_eval


def rows(n: int = 200) -> list[cascade_eval.Row]:
    rng = np.random.default_rng(4)
    out = []
    for i in range(n):
        ok = bool(rng.random() < 0.8)
        lp = float(rng.normal(-0.05 if ok else -1.2, 0.1))
        out.append(
            cascade_eval.Row(
                ("s", str(i)), "qa", float(ok), float(rng.random() < 0.95), 0.0, 0.01, lp, True
            )
        )
    return out


def test_offline_cascade_beats_always_strong_on_cost_within_a_point() -> None:
    train, test = rows(), rows(300)
    calibration = cascade_eval.fit_calibration(train, "weak")
    assert "weak/qa" in calibration.maps
    threshold = cascade_eval.tune(train, cascade_eval.scores(train, "weak", calibration))
    report = cascade_eval.evaluate(test, cascade_eval.scores(test, "weak", calibration), threshold)
    assert report.cost_vs_strong.estimate < 0
    assert report.quality_vs_strong.low >= -0.01
    assert 0.1 < report.escalation_rate < 0.4
    broken = [
        cascade_eval.Row(r.item, r.task, r.weak_ok, r.strong_ok, 0.0, 0.01, None, False)
        for r in test[:5]
    ]
    assert list(cascade_eval.scores(broken, "weak", calibration)) == [0.0] * 5
    cells = [
        {
            "suite": "s",
            "item_id": "1",
            "model": "weak",
            "task": "qa",
            "acceptable": True,
            "cost_usd": 0,
            "mean_logprob": -0.1,
        },
        {
            "suite": "s",
            "item_id": "1",
            "model": "strong",
            "task": "qa",
            "acceptable": False,
            "cost_usd": 0.01,
        },
        {"suite": "s", "item_id": "2", "model": "weak", "task": "qa", "acceptable": True},
    ]
    assert len(cascade_eval.rows_from(cells, "weak", "strong")) == 1
