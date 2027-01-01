"""The prior predictor, which needs no embedding and serves the cold start (design section 7.5).

Each (task, model) pair has a Beta posterior, which is a distribution over
an acceptance rate built from successes and failures, centred on the
catalog's prior for that task with the weight of four labels. Labels move it,
and so does the model's record on other tasks, because the centre is pulled
toward the model's overall mean, which is empirical Bayes shrinkage. Once a
prompt family has a label of its own for a model on a task, its own record on
that task is used on top of the task estimate, since one agent role tends to
behave alike, and the estimate is then only as certain as that record,
because the labels of other roles say little about this one. The labels of
one session count as one, which its models share by the steps each answered,
and the config's `router.prior` sets that, how many a family needs and whose
certainty its estimate has (ADR 0044). It also sets how many of a model's
labels on a role count and for how long, because what a model did months ago
says little about what it does today (ADR 0054).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, cast

from switchyard.core.config import PriorConfig
from switchyard.cost.catalog import CatalogEntry
from switchyard.routing.features import Features
from switchyard.routing.predictors.base import LabelStats, QualityEstimate, family_key

PRIOR_STRENGTH = 4.0
# Parts of a session's label, such as tenths, may add up to a hair less than the whole.
ROUNDING = 1e-9


@dataclass
class PriorPredictor:
    entries: Mapping[str, CatalogEntry]
    stats: LabelStats = field(default_factory=LabelStats)
    strength: float = PRIOR_STRENGTH
    global_prior: float = 0.7
    rule: PriorConfig = field(default_factory=PriorConfig)
    name: str = "prior"
    # 'catalog' until a bootstrap trains one on labels and saves it as a versioned artifact.
    version: str = "catalog"
    needs_embedding: ClassVar[bool] = False

    def _catalog_prior(self, model: str, task: str) -> float:
        entry = self.entries.get(model)
        return entry.quality_for(task, self.global_prior) if entry else self.global_prior

    def estimate(self, model: str, task: str, family: str | None) -> QualityEstimate:
        k = self.strength
        all_sum, all_n = self.stats.by_model.get(model, (0.0, 0))
        centre = (k * self._catalog_prior(model, task) + all_sum) / (k + all_n)
        task_sum, task_n = self.stats.by_task.get((task, model), (0.0, 0))
        mean = (task_sum + k * centre) / (task_n + k)
        weight = task_n + k
        support = own_n = float(task_n)
        failures = task_n - task_sum
        if family is not None:
            fam_sum, fam_n = self.stats.by_family.get((family_key(family, task), model), (0.0, 0))
            own_n, failures = 0.0, fam_n - fam_sum
            if fam_n + ROUNDING >= self.rule.family_min:
                own_n = float(fam_n)
                mean = (fam_sum + k * mean) / (fam_n + k)
                own = self.rule.family_certainty == "own"
                weight = fam_n + k if own else weight + fam_n
                support = float(fam_n) if own else support + fam_n
        mean = min(1.0, max(0.0, mean))
        std = math.sqrt(mean * (1.0 - mean) / (weight + 1.0))
        return QualityEstimate(mean, std, support, own_n, failures)

    def record(self, model: str, task: str, family: str | None) -> tuple[float, float]:
        """How many of the role's sessions that still count the model solved, and of how many."""
        if family is None:
            return self.stats.by_task.get((task, model), (0.0, 0.0))
        return self.stats.by_family.get((family_key(family, task), model), (0.0, 0.0))

    def predict(self, features: Features, models: Sequence[str]) -> dict[str, QualityEstimate]:
        return {m: self.estimate(m, features.task, features.prompt_family) for m in models}


def ruled_stats(rule: PriorConfig) -> LabelStats:
    """Sums with no labels yet, which count and forget them as `rule` says."""
    return LabelStats(
        per_session=rule.count == "session",
        max_labels=rule.max_labels,
        max_age_days=rule.max_age_days,
    )


def ruled_prior(entries: Mapping[str, CatalogEntry], rule: PriorConfig) -> PriorPredictor:
    """A prior with no labels yet that counts them and trusts a family's record as `rule` says."""
    return PriorPredictor(entries, ruled_stats(rule), rule=rule)


def stats_to_params(stats: LabelStats) -> dict[str, list[list[object]]]:
    """Label sums as plain lists, which is how a prior's labels travel in its artifact manifest."""
    return {
        "by_task": [[t, m, s, n] for (t, m), (s, n) in sorted(stats.by_task.items())],
        "by_family": [[f, m, s, n] for (f, m), (s, n) in sorted(stats.by_family.items())],
        "by_model": [[m, s, n] for m, (s, n) in sorted(stats.by_model.items())],
    }


def stats_from_params(params: Mapping[str, object]) -> LabelStats:
    stats = LabelStats()
    for row in _rows(params.get("by_task")):
        stats.by_task[(str(row[0]), str(row[1]))] = (float(row[2]), float(row[3]))
    for row in _rows(params.get("by_family")):
        stats.by_family[(str(row[0]), str(row[1]))] = (float(row[2]), float(row[3]))
    for row in _rows(params.get("by_model")):
        stats.by_model[str(row[0])] = (float(row[1]), float(row[2]))
    return stats


def _rows(value: object) -> list[list[Any]]:
    return (
        [list(cast(list[Any], r)) for r in cast(list[Any], value)]
        if isinstance(value, list)
        else []
    )
