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
    """Sums of acceptance labels, each between 0 and 1, by task, by prompt family and task, and by model.

    The steps of an agent's session usually share one outcome, such as a task
    that was solved or not, so with `per_session` the labels of a session on
    one model, task and family count as a single label, which is their mean,
    and a label without a session counts on its own (ADR 0044).
    """

    per_session: bool = True
    by_task: dict[tuple[str, str], tuple[float, int]] = field(
        default_factory=lambda: dict[tuple[str, str], tuple[float, int]]()
    )
    by_family: dict[tuple[str, str], tuple[float, int]] = field(
        default_factory=lambda: dict[tuple[str, str], tuple[float, int]]()
    )
    by_model: dict[str, tuple[float, int]] = field(
        default_factory=lambda: dict[str, tuple[float, int]]()
    )

    # Each session's own labels, from which its one label is worked out again whenever one
    # arrives, changes or is taken back.
    _sessions: dict[tuple[str, str, str, str | None], tuple[float, int]] = field(
        default_factory=lambda: dict[tuple[str, str, str, str | None], tuple[float, int]]()
    )

    def add(
        self, *, model: str, task: str, family: str | None, label: float, session: str | None = None
    ) -> None:
        self._count(model, task, family, label, 1, session)

    def remove(
        self, *, model: str, task: str, family: str | None, label: float, session: str | None = None
    ) -> None:
        """Take back a label added before, which is how a replaced label stops counting."""
        self._count(model, task, family, label, -1, session)

    def _count(
        self,
        model: str,
        task: str,
        family: str | None,
        label: float,
        sign: int,
        session: str | None,
    ) -> None:
        if not 0.0 <= label <= 1.0:
            raise ValueError("labels are acceptance scores between 0 and 1")
        change = (sign * label, sign)
        if self.per_session and session is not None:
            key = (session, model, task, family)
            before = self._sessions.get(key, (0.0, 0))
            after = _plus(before, change)
            if after[1] > 0:
                self._sessions[key] = after
            else:
                self._sessions.pop(key, None)
            old, new = _as_one(before), _as_one(after)
            change = (new[0] - old[0], new[1] - old[1])
        self.by_task[(task, model)] = _plus(self.by_task.get((task, model)), change)
        if family is not None:
            named = (family_key(family, task), model)
            self.by_family[named] = _plus(self.by_family.get(named), change)
        self.by_model[model] = _plus(self.by_model.get(model), change)


def family_key(family: str, task: str) -> str:
    """Family statistics are kept per task too, because a prompt family with no system prompt
    and no tools is shared by every request of an app, whatever its task."""
    return f"{family}/{task}"


def _plus(current: tuple[float, int] | None, change: tuple[float, int]) -> tuple[float, int]:
    total, n = current or (0.0, 0)
    return total + change[0], n + change[1]


def _as_one(labels: tuple[float, int]) -> tuple[float, int]:
    """A session's labels as the one label they count for, which is their mean."""
    total, n = labels
    return (total / n, 1) if n > 0 else (0.0, 0)
