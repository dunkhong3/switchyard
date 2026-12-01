"""The output-length model, which predicts how many tokens each model will write for a task (design section 8.5).

It keeps the mean and the 95th percentile of output tokens per model and
task, learned from the eval matrix, and every prediction is clamped to the
request's own output limit. Estimates use the mean, while reservations
never use predictions and always assume the worst case. Where it has no
data, the router falls back to the catalog's `output_tokens_prior`. The
design suggests gradient boosting with a quantile loss, but a table per
model and task loads as plain numpy, as every router artifact must, and the
pinball loss stored with it says how well it does.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

F = npt.NDArray[np.float64]


@dataclass(frozen=True)
class LengthModel:
    models: list[str]
    tasks: list[str]
    mean: F
    p95: F
    counts: npt.NDArray[np.int64]
    version: str = "v0"

    def predict(
        self, model: str, task: str, max_output_tokens: int | None = None
    ) -> tuple[int, int] | None:
        """The mean and 95th percentile of output tokens, or None when there is no data for the pair."""
        if model not in self.models or task not in self.tasks:
            return None
        m, t = self.models.index(model), self.tasks.index(task)
        if self.counts[m, t] == 0:
            return None
        mean, p95 = round(float(self.mean[m, t])), round(float(self.p95[m, t]))
        if max_output_tokens is not None:
            mean, p95 = min(mean, max_output_tokens), min(p95, max_output_tokens)
        return mean, p95

    def save(self, folder: Path, metrics: dict[str, float]) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / "arrays.npz", mean=self.mean, p95=self.p95, counts=self.counts)
        meta = {
            "models": self.models,
            "tasks": self.tasks,
            "version": self.version,
            "metrics": metrics,
        }
        (folder / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, folder: Path) -> LengthModel:
        meta = json.loads((folder / "manifest.json").read_text())
        with np.load(folder / "arrays.npz", allow_pickle=False) as data:
            return cls(
                models=list(meta["models"]),
                tasks=list(meta["tasks"]),
                mean=np.asarray(data["mean"], dtype=np.float64),
                p95=np.asarray(data["p95"], dtype=np.float64),
                counts=np.asarray(data["counts"], dtype=np.int64),
                version=str(meta.get("version", "v0")),
            )


def pinball(y: F, q: F, tau: float) -> float:
    """The quantile loss, which is how a predicted percentile is judged."""
    diff = y - q
    return float(np.mean(np.maximum(tau * diff, (tau - 1) * diff))) if len(y) else 0.0
