"""What every quality predictor returns and the label counts the prior one reads (design section 7.5)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import NamedTuple, Protocol

from switchyard.routing.features import Features


class QualityEstimate(NamedTuple):
    mean: float
    std: float
    support: float

    def lcb(self, z: float = 1.0) -> float:
        """The lower confidence bound that floors are checked on, so thin evidence cannot pass a floor."""
        return self.mean - z * self.std


class QualityPredictor(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def version(self) -> str: ...

    def predict(self, features: Features, models: Sequence[str]) -> dict[str, QualityEstimate]: ...


@dataclass
class LabelStats:
    """Sums of acceptance labels, each between 0 and 1, by task, by prompt family and task, and by model."""

    by_task: dict[tuple[str, str], tuple[float, int]] = field(
        default_factory=lambda: dict[tuple[str, str], tuple[float, int]]()
    )
    by_family: dict[tuple[str, str], tuple[float, int]] = field(
        default_factory=lambda: dict[tuple[str, str], tuple[float, int]]()
    )
    by_model: dict[str, tuple[float, int]] = field(
        default_factory=lambda: dict[str, tuple[float, int]]()
    )

    def add(self, *, model: str, task: str, family: str | None, label: float) -> None:
        self._count(model, task, family, label, 1)

    def remove(self, *, model: str, task: str, family: str | None, label: float) -> None:
        """Take back a label added before, which is how a replaced label stops counting."""
        self._count(model, task, family, label, -1)

    def _count(self, model: str, task: str, family: str | None, label: float, sign: int) -> None:
        if not 0.0 <= label <= 1.0:
            raise ValueError("labels are acceptance scores between 0 and 1")
        self.by_task[(task, model)] = _plus(self.by_task.get((task, model)), label, sign)
        if family is not None:
            key = (family_key(family, task), model)
            self.by_family[key] = _plus(self.by_family.get(key), label, sign)
        self.by_model[model] = _plus(self.by_model.get(model), label, sign)


def family_key(family: str, task: str) -> str:
    """Family statistics are kept per task too, because a prompt family with no system prompt
    and no tools is shared by every request of an app, whatever its task."""
    return f"{family}/{task}"


def _plus(current: tuple[float, int] | None, label: float, sign: int = 1) -> tuple[float, int]:
    total, n = current or (0.0, 0)
    return total + sign * label, n + sign
