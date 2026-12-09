"""The router gate's calibration limit on templates a router never saw (ADR 0017)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from switchyard.core.config import BootstrapConfig
from switchyard.evals.router_eval import RouterReport
from switchyard.evals.stats import Interval
from switchyard.training.bootstrap import BootstrapSettings, calibrated


def report(ece: dict[str, float], labels: dict[str, int]) -> RouterReport:
    models = sorted(ece)
    gap = Interval(0.6, 0.5, 0.7)
    return RouterReport(models, models[0], models[-1], gap, {}, ece, {}, labels)


def test_a_model_with_enough_labels_must_be_within_the_limit() -> None:
    errors = {"haiku": 0.056, "sonnet": 0.072, "fable": 0.028}
    many = {"haiku": 1000, "sonnet": 1000, "fable": 1000}
    # Errors like the bootstrap's on unseen templates pass the unseen limit but not 0.05.
    assert calibrated(report(errors, many), list(errors), 0.10, 200)
    assert not calibrated(report(errors, many), list(errors), 0.05, 200)
    # A model with too few labels is not held to the limit at all.
    few = {**many, "sonnet": 150}
    assert calibrated(report(errors, few), list(errors), 0.06, 200)
    assert not calibrated(report({**errors, "haiku": 0.11}, many), list(errors), 0.10, 200)


def test_the_unseen_limit_defaults_to_twice_the_design_limit_and_stays_a_rate() -> None:
    assert BootstrapConfig().ece_max_unseen == 0.10
    assert (
        BootstrapSettings(out_dir=None, artifacts_root=None, results_dir=None).ece_max_unseen
        == 0.10
    )  # type: ignore[arg-type]
    for bad in (0.0, 1.5):
        with pytest.raises(ValidationError):
            BootstrapConfig(ece_max_unseen=bad)
