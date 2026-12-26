"""The learned quality predictors, run with numpy alone (design section 7.5).

`knn` looks up the labelled prompts nearest to the request's embedding and
blends their outcomes with the prior. `logreg` is one logistic regression
per model, `mlp` is a small network with a shared trunk and one output per
model, and `mf` is the matrix factorization of RouteLLM. The last three read
the same encoded features, which are the embedding reduced to 64 numbers
by PCA, which is a projection onto the directions that vary most, plus the
lexical features, the task and the token count, and, when they were trained
with it, the request's structure, which is its tools, schema, tool results
and messages (M25). Every predictor passes its
raw probability through an isotonic calibration map fitted on held-out
labels, and a model the artifact has never seen falls back to the prior.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from switchyard.routing.features import Features, structure
from switchyard.routing.predictors import artifacts
from switchyard.routing.predictors.base import QualityEstimate, QualityPredictor
from switchyard.routing.predictors.prior import PriorPredictor, stats_from_params
from switchyard.routing.tasks import TAXONOMY

F = npt.NDArray[np.float64]
KINDS = ("knn", "logreg", "mlp", "mf")
# The promoted entry that `live` resolves to, which names a predictor and its version.
ROUTER = "router"


def sigmoid(x: F) -> F:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


@dataclass(frozen=True)
class Encoder:
    """Turns features into the vector the parametric predictors read."""

    pca_mean: F
    pca_components: F
    lex_mean: F
    lex_std: F
    # The request's structure, standardized, for an encoder trained with it, and None for one
    # trained before it existed, whose artifacts hold no such arrays.
    struct_mean: F | None = None
    struct_std: F | None = None

    @property
    def width(self) -> int:
        extra = 0 if self.struct_mean is None else len(self.struct_mean)
        return int(self.pca_components.shape[0]) + len(self.lex_mean) + len(TAXONOMY) + 1 + extra

    def encode_parts(
        self,
        emb: npt.NDArray[Any],
        lexical: Sequence[float],
        task: str,
        tokens: int,
        shape: Sequence[float] = (),
    ) -> F:
        reduced = (np.asarray(emb, dtype=np.float64) - self.pca_mean) @ self.pca_components.T
        lex = (np.asarray(lexical, dtype=np.float64) - self.lex_mean) / self.lex_std
        onehot = np.zeros(len(TAXONOMY))
        onehot[TAXONOMY.index(task) if task in TAXONOMY else TAXONOMY.index("other")] = 1.0
        parts = [reduced, lex, onehot, [math.log1p(max(tokens, 0)) / 10.0]]
        if self.struct_mean is not None and self.struct_std is not None:
            parts.append((np.asarray(shape, dtype=np.float64) - self.struct_mean) / self.struct_std)
        return np.concatenate(parts)

    def encode(self, features: Features) -> F | None:
        if features.emb is None:
            return None
        tokens = max(features.input_tokens.values(), default=0)
        return self.encode_parts(
            features.emb, features.lexical, features.task, tokens, structure(features)
        )

    @classmethod
    def from_arrays(cls, arrays: artifacts.Arrays) -> Encoder:
        shaped = "struct_mean" in arrays
        return cls(
            pca_mean=arrays["pca_mean"].astype(np.float64),
            pca_components=arrays["pca_components"].astype(np.float64),
            lex_mean=arrays["lex_mean"].astype(np.float64),
            lex_std=arrays["lex_std"].astype(np.float64),
            struct_mean=arrays["struct_mean"].astype(np.float64) if shaped else None,
            struct_std=arrays["struct_std"].astype(np.float64) if shaped else None,
        )

    def arrays(self) -> artifacts.Arrays:
        out = {
            "pca_mean": self.pca_mean,
            "pca_components": self.pca_components,
            "lex_mean": self.lex_mean,
            "lex_std": self.lex_std,
        }
        if self.struct_mean is not None and self.struct_std is not None:
            out |= {"struct_mean": self.struct_mean, "struct_std": self.struct_std}
        return out


def calibrate(arrays: artifacts.Arrays, index: int, raw: float) -> float:
    """The calibrated probability from a model's isotonic map, stored as padded x and y rows."""
    count: Any = arrays["cal_n"][index]
    n = int(count)
    if n == 0:
        return float(np.clip(raw, 0.0, 1.0))
    xs: F = np.asarray(arrays["cal_x"][index][:n], dtype=np.float64)
    ys: F = np.asarray(arrays["cal_y"][index][:n], dtype=np.float64)
    value: Any = np.interp(raw, xs, ys)
    return float(value)


@dataclass
class Learned:
    """What every learned predictor shares, which is its artifact, its models and its fallback."""

    manifest: artifacts.Manifest
    arrays: artifacts.Arrays
    prior: QualityPredictor
    needs_embedding: bool = True

    @property
    def name(self) -> str:
        return self.manifest.predictor

    @property
    def version(self) -> str:
        return self.manifest.version

    def raw(self, features: Features, index: int) -> tuple[float, float] | None:
        """The uncalibrated probability and its weight of evidence, or None to fall back."""
        raise NotImplementedError

    def predict(self, features: Features, models: Sequence[str]) -> dict[str, QualityEstimate]:
        prior = self.prior.predict(features, models)
        out: dict[str, QualityEstimate] = {}
        for model in models:
            if model not in self.manifest.models or features.emb is None:
                out[model] = prior[model]
                continue
            index = self.manifest.models.index(model)
            found = self.raw(features, index)
            if found is None:
                out[model] = prior[model]
                continue
            raw, weight = found
            q = min(1.0, max(0.0, calibrate(self.arrays, index, raw)))
            std = math.sqrt(q * (1.0 - q) / (weight + 1.0))
            # Its training labels near this request are its own evidence, while failures come
            # from the live labels, which only the prior counts.
            out[model] = QualityEstimate(q, std, weight, weight, prior[model].failures)
        return out


@dataclass
class KnnPredictor(Learned):
    def raw(self, features: Features, index: int) -> tuple[float, float] | None:
        params = self.manifest.params
        k, temperature = int(params["k"]), float(params["temperature"])
        kappa, ood = float(params["kappa"]), float(params["ood_similarity"])
        emb = np.asarray(features.emb, dtype=np.float32)
        labels = self.arrays["labels"][:, index]
        known = ~np.isnan(labels)
        if not known.any():
            return None
        sims = self.arrays["embeddings"][known] @ emb
        ys = labels[known]
        top = np.argsort(-sims)[:k]
        best = float(sims[top[0]])
        # Weights relative to the nearest neighbour, so the nearest counts as
        # one label and the prior's weight kappa means a fixed number of labels.
        weights = np.exp((sims[top] - best) / temperature)
        prior_q = self.prior.predict(features, [self.manifest.models[index]])
        q_prior = next(iter(prior_q.values())).mean
        if best < ood:
            kappa *= 2.0
        total = float(weights.sum())
        q = (float(weights @ ys[top]) + kappa * q_prior) / (total + kappa)
        return q, total


@dataclass
class LogregPredictor(Learned):
    def __post_init__(self) -> None:
        self.encoder = Encoder.from_arrays(self.arrays)

    def raw(self, features: Features, index: int) -> tuple[float, float] | None:
        x = self.encoder.encode(features)
        if x is None:
            return None
        logit = float(x @ self.arrays["weights"][index] + self.arrays["bias"][index])
        return float(sigmoid(np.array(logit))), float(self.arrays["support"][index])


@dataclass
class MlpPredictor(Learned):
    def __post_init__(self) -> None:
        self.encoder = Encoder.from_arrays(self.arrays)

    def raw(self, features: Features, index: int) -> tuple[float, float] | None:
        x = self.encoder.encode(features)
        if x is None:
            return None
        hidden = np.maximum(0.0, x @ self.arrays["w1"] + self.arrays["b1"])
        logit = float(hidden @ self.arrays["w2"][:, index] + self.arrays["b2"][index])
        return float(sigmoid(np.array(logit))), float(self.arrays["support"][index])


@dataclass
class MfPredictor(Learned):
    def __post_init__(self) -> None:
        self.encoder = Encoder.from_arrays(self.arrays)

    def raw(self, features: Features, index: int) -> tuple[float, float] | None:
        x = self.encoder.encode(features)
        if x is None:
            return None
        projected = x @ self.arrays["proj"].T + self.arrays["proj_bias"]
        logit = float(self.arrays["head"] @ (self.arrays["model_vec"][index] * projected))
        logit += float(self.arrays["model_bias"][index])
        return float(sigmoid(np.array(logit))), float(self.arrays["support"][index])


CLASSES: dict[str, type[Learned]] = {
    "knn": KnnPredictor,
    "logreg": LogregPredictor,
    "mlp": MlpPredictor,
    "mf": MfPredictor,
}


def load_predictor(
    root: Path, spec: str, prior: QualityPredictor, embedder: str
) -> QualityPredictor:
    """The predictor a spec names, which is `prior`, a version such as `knn@v1` or `knn@live`, or
    `live` for whatever the bootstrap last promoted, falling back to the given prior when the
    artifact does not exist or was trained with another embedder."""
    if spec == "live":
        entry = artifacts.promoted(root).get(ROUTER)
        if entry is None:
            return prior
        spec = f"{entry['name']}@{entry['version']}"
    name = spec.partition("@")[0]
    if name not in CLASSES and name != "prior":
        return prior
    folder = artifacts.resolve(root, spec) if "@" in spec else None
    if folder is None:
        return prior
    manifest, arrays = artifacts.load(folder)
    if name == "prior":
        if not isinstance(prior, PriorPredictor):
            return prior
        return PriorPredictor(
            prior.entries,
            stats_from_params(manifest.params),
            rule=prior.rule,
            version=manifest.version,
        )
    if manifest.embedder != embedder:
        return prior
    return CLASSES[manifest.predictor](manifest=manifest, arrays=arrays, prior=prior)
