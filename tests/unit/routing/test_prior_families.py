from __future__ import annotations

import pytest

from support.catalog import entry
from switchyard.routing.predictors.base import LabelStats
from switchyard.routing.predictors.prior import PriorPredictor


def test_a_family_s_labels_on_one_task_do_not_move_another_task() -> None:
    """Regression test, since a family's labels were pooled over every task, and a family with
    no system prompt is shared by every request of an app."""
    stats = LabelStats()
    for _ in range(40):
        stats.add(model="fake/a", task="reason", family="shared", label=0.0)
    for _ in range(40):
        stats.add(model="fake/a", task="extract", family="shared", label=1.0)
    prior = PriorPredictor({"fake/a": entry(model="fake/a", quality_prior={"default": 0.5})}, stats)
    assert prior.estimate("fake/a", "extract", "shared").mean > 0.9
    assert prior.estimate("fake/a", "reason", "shared").mean < 0.1
    assert prior.estimate("fake/a", "extract", "shared").support == pytest.approx(80)
