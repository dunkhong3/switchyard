"""The prior predictor, which needs no embedding and serves the cold start (design section 7.5).

Each (task, model) pair has a Beta posterior, which is a distribution over
an acceptance rate built from successes and failures, centred on the
catalog's prior for that task with the weight of four labels. Labels move it,
and so does the model's record on other tasks, because the centre is pulled
toward the model's overall mean, which is empirical Bayes shrinkage. Once a
prompt family has 20 labels for a model on a task, the family's own record
on that task is used on top of the task estimate, since one agent role
tends to behave alike.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from switchyard.cost.catalog import CatalogEntry
from switchyard.routing.features import Features
from switchyard.routing.predictors.base import LabelStats, QualityEstimate, family_key

PRIOR_STRENGTH = 4.0
FAMILY_MIN_LABELS = 20


@dataclass
class PriorPredictor:
    entries: Mapping[str, CatalogEntry]
    stats: LabelStats = field(default_factory=LabelStats)
    strength: float = PRIOR_STRENGTH
    global_prior: float = 0.7
    name: str = "prior"
    version: str = "v1"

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
        support = float(task_n)
        if family is not None:
            fam_sum, fam_n = self.stats.by_family.get((family_key(family, task), model), (0.0, 0))
            if fam_n >= FAMILY_MIN_LABELS:
                mean = (fam_sum + k * mean) / (fam_n + k)
                weight += fam_n
                support += fam_n
        mean = min(1.0, max(0.0, mean))
        std = math.sqrt(mean * (1.0 - mean) / (weight + 1.0))
        return QualityEstimate(mean, std, support)

    def predict(self, features: Features, models: Sequence[str]) -> dict[str, QualityEstimate]:
        return {m: self.estimate(m, features.task, features.prompt_family) for m in models}
