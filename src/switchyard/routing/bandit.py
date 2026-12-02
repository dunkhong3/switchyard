"""The `lin_ts` bandit, which is linear Thompson sampling for each model (design section 7.9).

Each model has a Bayesian linear regression of its reward residual on the
request's features, where the reward is r = y - lambda c, the label y minus
the cost weighed by lambda, and the residual is what is left after the base
policy's utility, which acts as the prior offset. Thompson sampling draws one
coefficient vector from each model's posterior and picks the model whose
offset plus sampled residual is highest, so a model the posterior is unsure
of is tried in proportion to its chance of being best, and a sure one
settles. The propensity of the choice is the share of 200 further draws in
which it wins, which the ledger keeps for off-policy estimates.

The features are a constant, the task as a one-hot vector, the log of the
input and output token counts, and the routing embedding projected on up to
64 principal components, which a nightly job fits on stored embeddings. The
posterior is updated only by that job, in batch from the ledger, and never on
the request path, so a request never waits for learning.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from switchyard.routing.tasks import TAXONOMY

Vector = npt.NDArray[np.float64]
DRAWS = 200
PCA_COMPONENTS = 64


@dataclass
class Arm:
    """One model's posterior, kept as its precision matrix and the vector B^-1 b solves for."""

    precision: Vector
    target: Vector
    count: int = 0

    @classmethod
    def prior(cls, dim: int, ridge: float) -> Arm:
        return cls(np.eye(dim) * ridge, np.zeros(dim))

    def mean(self) -> Vector:
        return np.linalg.solve(self.precision, self.target)

    def covariance(self, noise: float) -> Vector:
        return noise**2 * np.linalg.inv(self.precision)


@dataclass
class LinTS:
    version: str
    dim: int
    ridge: float = 1.0
    noise: float = 0.25
    tasks: tuple[str, ...] = TAXONOMY
    arms: dict[str, Arm] = field(default_factory=lambda: dict[str, Arm]())
    pca_mean: Vector | None = None
    pca_components: Vector | None = None
    _cache: dict[str, tuple[Vector, Vector]] = field(
        default_factory=lambda: dict[str, tuple[Vector, Vector]](), repr=False
    )

    @classmethod
    def empty(cls, version: str, components: int = 0, **kw: Any) -> LinTS:
        tasks = tuple(kw.pop("tasks", TAXONOMY))
        return cls(version=version, dim=3 + len(tasks) + components, tasks=tasks, **kw)

    def features(self, task: str, input_tokens: int, output_tokens: int, emb: Any | None) -> Vector:
        onehot = [1.0 if task == t else 0.0 for t in self.tasks]
        counts = [math.log1p(max(input_tokens, 0)) / 10.0, math.log1p(max(output_tokens, 0)) / 10.0]
        components = 0 if self.pca_components is None else self.pca_components.shape[0]
        projected = np.zeros(components)
        if components and emb is not None and self.pca_mean is not None:
            assert self.pca_components is not None
            projected = self.pca_components @ (np.asarray(emb, dtype=np.float64) - self.pca_mean)
        return np.concatenate([[1.0], onehot, counts, projected])

    def arm(self, model: str) -> Arm:
        return self.arms.get(model) or Arm.prior(self.dim, self.ridge)

    def _posterior(self, model: str) -> tuple[Vector, Vector]:
        """A model's posterior mean and covariance, worked out once until the next update."""
        found = self._cache.get(model)
        if found is None:
            arm = self.arm(model)
            found = (arm.mean(), arm.covariance(self.noise))
            self._cache[model] = found
        return found

    def residuals(self, models: Sequence[str], x: Vector) -> tuple[Vector, Vector]:
        """Each model's posterior mean and standard deviation of the residual at x."""
        means, sds = np.empty(len(models)), np.empty(len(models))
        for i, model in enumerate(models):
            mean, cov = self._posterior(model)
            means[i] = float(mean @ x)
            sds[i] = math.sqrt(max(float(x @ cov @ x), 0.0))
        return means, sds

    def choose(
        self,
        models: Sequence[str],
        offsets: Mapping[str, float],
        x: Vector,
        rng: random.Random,
        draws: int = DRAWS,
    ) -> dict[str, Any]:
        """Thompson-sample a model, with its propensity and every model's share of the draws.

        At a fixed x each model's sampled residual is one normal variable, so the
        draws need only the posterior's mean and spread along x.
        """
        base = np.array([offsets[m] for m in models])
        means, sds = self.residuals(models, x)
        sampler = np.random.default_rng(rng.getrandbits(64))
        chosen = models[int(np.argmax(base + means + sds * sampler.standard_normal(len(models))))]
        sampled = base + means + sds * sampler.standard_normal((draws, len(models)))
        wins = np.bincount(np.argmax(sampled, axis=1), minlength=len(models))
        share = {m: float(w) / draws for m, w in zip(models, wins, strict=True)}
        greedy = models[int(np.argmax(base + means))]
        # A choice that no further draw picked still happened, so its share is at least one draw.
        propensity = max(share[chosen], 1.0 / draws)
        return {
            "chosen": chosen,
            "greedy": greedy,
            "propensity": propensity,
            "explored": chosen != greedy,
            "shares": share,
        }

    def update(self, rows: Sequence[tuple[str, Vector, float]]) -> None:
        """Add a batch of (model, features, residual) rows to the posteriors."""
        self._cache.clear()
        for model, x, residual in rows:
            arm = self.arms.setdefault(model, Arm.prior(self.dim, self.ridge))
            arm.precision = arm.precision + np.outer(x, x)
            arm.target = arm.target + x * residual
            arm.count += 1

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": "lin_ts",
            "version": self.version,
            "dim": self.dim,
            "ridge": self.ridge,
            "noise": self.noise,
            "tasks": list(self.tasks),
            "pca_mean": None if self.pca_mean is None else self.pca_mean.tolist(),
            "pca_components": None if self.pca_components is None else self.pca_components.tolist(),
            "arms": {
                m: {
                    "precision": a.precision.tolist(),
                    "target": a.target.tolist(),
                    "count": a.count,
                }
                for m, a in sorted(self.arms.items())
            },
        }

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> LinTS:
        def array(value: Any) -> Vector | None:
            return None if value is None else np.asarray(value, dtype=np.float64)

        model = cls(
            version=str(raw["version"]),
            dim=int(raw["dim"]),
            ridge=float(raw["ridge"]),
            noise=float(raw["noise"]),
            tasks=tuple(raw["tasks"]),
            pca_mean=array(raw.get("pca_mean")),
            pca_components=array(raw.get("pca_components")),
        )
        for name, arm in raw.get("arms", {}).items():
            model.arms[name] = Arm(
                np.asarray(arm["precision"], dtype=np.float64),
                np.asarray(arm["target"], dtype=np.float64),
                int(arm.get("count", 0)),
            )
        return model

    def save(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.version}.json"
        path.write_text(json.dumps(self.to_json()))
        return path


def load(folder: Path, version: str) -> LinTS | None:
    path = folder / f"{version}.json"
    return LinTS.from_json(json.loads(path.read_text())) if path.exists() else None
