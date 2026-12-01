"""The task a request is, which picks the quality statistics the router trusts (design section 7.3).

A task named by the client always wins. Otherwise ordered rules look for
clear signs in the routing text, such as a code fence or the word
'summarize', and when no rule fires a logistic regression on the embedding,
which is a linear model that turns the vector into one probability per task,
gives its best guess, which counts only at 0.5 or above. Anything left is
'other'. The model is trained offline with `train` and loaded as an artifact
that names the embedder it was trained with, so an artifact made for another
embedder is never used.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from switchyard.routing.embed import Embedder
from switchyard.routing.features import Features

TAXONOMY: tuple[str, ...] = (
    "extract",
    "classify",
    "summarize",
    "rewrite",
    "chat",
    "qa",
    "reason",
    "code",
    "plan",
    "tool_step",
    "judge",
    "other",
)
TAXONOMY_VERSION = "tasks-2026-11"
MIN_CONFIDENCE = 0.5


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


# Ordered from the most specific sign to the least, so 'grade this code'
# is judged before it is taken for code.
RULES: tuple[tuple[str, float, re.Pattern[str]], ...] = (
    (
        "judge",
        0.8,
        _rx(
            r"\b(grade|score|rate|evaluate|judge)\b.{0,60}\b(answer|response|output|essay|submission|reply)\b|\bis (this|the) answer (correct|right)\b"
        ),
    ),
    (
        "code",
        0.8,
        _rx(
            r"```|\b(python|javascript|typescript|golang|rust|java|sql|regex|bash|function|refactor|stack ?trace|traceback|compile|unit tests?|bug)\b|\bdef \w+\(|\bclass \w+[:(]"
        ),
    ),
    ("summarize", 0.8, _rx(r"\b(summari[sz]e|summary|tl;?dr|key points|condense)\b")),
    (
        "extract",
        0.75,
        _rx(r"\b(extract|pull out|parse)\b|\breturn (the )?(fields|entities|values)\b"),
    ),
    (
        "classify",
        0.75,
        _rx(
            r"\b(classify|categori[sz]e|which category|sentiment|label (this|the|each))\b|\bis this (spam|positive|negative)\b"
        ),
    ),
    (
        "rewrite",
        0.75,
        _rx(
            r"\b(rewrite|rephrase|paraphrase|translate|proofread|polish|reword)\b|\bfix (the |my )?grammar\b|\bmake (it|this) (more|less|shorter|longer)\b"
        ),
    ),
    (
        "reason",
        0.7,
        _rx(
            r"\b(prove|solve|calculate|compute|how many|probability|equation|derive|step by step)\b"
        ),
    ),
    (
        "plan",
        0.7,
        _rx(r"\b(plan|roadmap|itinerary|schedule|strategy for|steps to|break (this|it) down)\b"),
    ),
    ("chat", 0.7, _rx(r"^\s*(hi|hello|hey|thanks|thank you|good (morning|evening))\b")),
    (
        "qa",
        0.6,
        _rx(r"^\s*(what|who|when|where|why|how|which|explain|define)\b|\?\s*$"),
    ),
)


def rule_task(text: str) -> tuple[str, float] | None:
    for task, confidence, pattern in RULES:
        if pattern.search(text):
            return task, confidence
    return None


@dataclass(frozen=True)
class TaskModel:
    """A softmax regression from embeddings to tasks, run with numpy alone."""

    classes: tuple[str, ...]
    weights: npt.NDArray[np.float32]
    bias: npt.NDArray[np.float32]
    embedder: str
    version: str
    data_sha256: str = ""

    def probabilities(self, emb: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
        logits = self.weights.astype(np.float64) @ emb.astype(np.float64) + self.bias
        logits -= logits.max()
        exp = np.exp(logits)
        return exp / exp.sum()

    def predict(self, emb: npt.NDArray[np.float32]) -> tuple[str, float]:
        probs = self.probabilities(emb)
        best = int(np.argmax(probs))
        return self.classes[best], float(probs[best])

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / "weights.npz", weights=self.weights, bias=self.bias)
        meta = {
            "classes": list(self.classes),
            "embedder": self.embedder,
            "version": self.version,
            "taxonomy_version": TAXONOMY_VERSION,
            "data_sha256": self.data_sha256,
        }
        (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    @classmethod
    def load(cls, folder: Path) -> TaskModel:
        meta: dict[str, Any] = json.loads((folder / "meta.json").read_text())
        with np.load(folder / "weights.npz") as arrays:
            weights = np.asarray(arrays["weights"], dtype=np.float32)
            bias = np.asarray(arrays["bias"], dtype=np.float32)
        return cls(
            classes=tuple(meta["classes"]),
            weights=weights,
            bias=bias,
            embedder=str(meta["embedder"]),
            version=str(meta["version"]),
            data_sha256=str(meta.get("data_sha256", "")),
        )


def train(
    texts: Sequence[str],
    tasks: Sequence[str],
    embedder: Embedder,
    *,
    version: str,
    epochs: int = 400,
    learning_rate: float = 2.0,
    l2: float = 1e-3,
) -> TaskModel:
    """Fit the softmax regression by full-batch gradient descent, which is plenty for a few thousand prompts."""
    unknown = sorted(set(tasks) - set(TAXONOMY))
    if unknown:
        raise ValueError(f"unknown tasks {unknown}")
    classes = tuple(t for t in TAXONOMY if t in set(tasks))
    x = embedder.embed(list(texts)).astype(np.float64)
    y = np.zeros((len(tasks), len(classes)))
    for i, task in enumerate(tasks):
        y[i, classes.index(task)] = 1.0
    w = np.zeros((len(classes), x.shape[1]))
    b = np.zeros(len(classes))
    for _ in range(epochs):
        logits = x @ w.T + b
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        grad = (p - y) / len(tasks)
        w -= learning_rate * (grad.T @ x + l2 * w)
        b -= learning_rate * grad.sum(axis=0)
    digest = hashlib.sha256(json.dumps([list(texts), list(tasks)]).encode()).hexdigest()
    return TaskModel(
        classes=classes,
        weights=w.astype(np.float32),
        bias=b.astype(np.float32),
        embedder=embedder.name,
        version=version,
        data_sha256=digest,
    )


@dataclass(frozen=True)
class TaskClassifier:
    model: TaskModel | None = None

    @property
    def version(self) -> str:
        return f"{TAXONOMY_VERSION}/{self.model.version if self.model else 'rules'}"

    def classify(self, features: Features, hint: str | None = None) -> tuple[str, float, str]:
        """The task, its confidence and where it came from, which is 'hint', 'rules', 'model' or 'none'."""
        if hint is not None:
            return hint, 1.0, "hint"
        if features.turn_kind == "tool_followup":
            return "tool_step", 0.9, "rules"
        found = rule_task(features.routing_text)
        if found is not None:
            return found[0], found[1], "rules"
        if self.model is not None and features.emb is not None:
            task, confidence = self.model.predict(features.emb)
            if confidence >= MIN_CONFIDENCE:
                return task, confidence, "model"
        return "other", 0.0, "none"


def load_classifier(artifacts_dir: str | Path, name: str, embedder: str) -> TaskClassifier:
    """The classifier named like 'tasks@v1' or 'tasks@live', with its model only when it exists and
    matches the embedder."""
    task_name, _, version = name.partition("@")
    if version == "live":
        promoted = Path(artifacts_dir) / "promoted.json"
        entry = json.loads(promoted.read_text()).get(task_name) if promoted.exists() else None
        if entry is None:
            return TaskClassifier()
        version = str(entry["version"])
    folder = Path(artifacts_dir) / task_name / (version or "v1")
    if not (folder / "meta.json").exists():
        return TaskClassifier()
    model = TaskModel.load(folder)
    return TaskClassifier(model if model.embedder == embedder else None)


def read_seed(path: Path) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    tasks: list[str] = []
    for line in path.read_text().splitlines():
        if line.strip():
            item: dict[str, str] = json.loads(line)
            texts.append(item["text"])
            tasks.append(item["task"])
    return texts, tasks
