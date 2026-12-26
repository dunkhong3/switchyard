"""What every quality predictor returns and the label counts the prior one reads (design section 7.5)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple, Protocol

from switchyard.routing.features import Features


class QualityEstimate(NamedTuple):
    mean: float
    std: float
    support: float
    # The evidence about this role itself, without which a model has proved nothing on it, and
    # how many of the role's own labels were failures, where a session counts as one label.
    own: float = 0.0
    failures: float = 0.0

    def lcb(self, z: float = 1.0) -> float:
        """The lower confidence bound that floors are checked on, so thin evidence cannot pass a floor."""
        return self.mean - z * self.std


class QualityPredictor(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def version(self) -> str: ...

    def predict(self, features: Features, models: Sequence[str]) -> dict[str, QualityEstimate]: ...


@dataclass(frozen=True)
class SessionLabels:
    """One session's labels on one task and prompt family, by the model that each is for, and how
    many of its steps each model answered, whether or not a step has a label."""

    labels: Mapping[str, tuple[float, float]] = field(
        default_factory=lambda: dict[str, tuple[float, float]]()
    )
    steps: Mapping[str, int] = field(default_factory=lambda: dict[str, int]())

    def parts(self) -> dict[str, tuple[float, float]]:
        """The one label that these count for, by model. Each labelled model has the part of the
        session that it answered, with the mean of its own labels, so none is credited with the
        steps of another, and one that answered every step has the whole label."""
        own = {m: max(n, self.steps.get(m, 0)) for m, (_, n) in self.labels.items()}
        everything = sum({**self.steps, **own}.values())
        shares = {m: n / everything for m, n in own.items()}
        return {m: (total / n * shares[m], shares[m]) for m, (total, n) in self.labels.items()}


@dataclass
class LabelStats:
    """Sums of acceptance labels, each between 0 and 1, by task, by prompt family and task, and by model.

    The steps of an agent's session usually share one outcome, such as a task
    that was solved or not, so with `per_session` the labels of a session on
    one task and family count as a single label, which the models that served
    the session share by the steps each of them answered (ADR 0044). A label
    without a session counts on its own.
    """

    per_session: bool = True
    by_task: dict[tuple[str, str], tuple[float, float]] = field(
        default_factory=lambda: dict[tuple[str, str], tuple[float, float]]()
    )
    by_family: dict[tuple[str, str], tuple[float, float]] = field(
        default_factory=lambda: dict[tuple[str, str], tuple[float, float]]()
    )
    by_model: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict[str, tuple[float, float]]()
    )

    # Each session's own labels on one task and family, from which its one label is shared out
    # again whenever one arrives, changes or is taken back.
    _sessions: dict[tuple[str, str, str | None], SessionLabels] = field(
        default_factory=lambda: dict[tuple[str, str, str | None], SessionLabels]()
    )

    def add(
        self,
        *,
        model: str,
        task: str,
        family: str | None,
        label: float,
        session: str | None = None,
        steps: Mapping[str, int] | None = None,
    ) -> None:
        """Count a label, where `steps` says how many steps of its session each model answered,
        and without it only the steps that have a label are known."""
        self._count(model, task, family, label, 1, session, steps)

    def remove(
        self,
        *,
        model: str,
        task: str,
        family: str | None,
        label: float,
        session: str | None = None,
        steps: Mapping[str, int] | None = None,
    ) -> None:
        """Take back a label added before, which is how a replaced label stops counting."""
        self._count(model, task, family, label, -1, session, steps)

    def _count(
        self,
        model: str,
        task: str,
        family: str | None,
        label: float,
        sign: int,
        session: str | None,
        steps: Mapping[str, int] | None,
    ) -> None:
        if not 0.0 <= label <= 1.0:
            raise ValueError("labels are acceptance scores between 0 and 1")
        changes: dict[str, tuple[float, float]] = {model: (sign * label, sign)}
        if self.per_session and session is not None:
            key = (session, task, family)
            before = self._sessions.get(key, SessionLabels())
            labels = {**before.labels, model: _plus(before.labels.get(model), changes[model])}
            labels = {m: found for m, found in labels.items() if found[1] > 0}
            after = SessionLabels(labels, steps or {})
            if labels:
                self._sessions[key] = after
            else:
                self._sessions.pop(key, None)
            old, new = before.parts(), after.parts()
            changes = {m: _plus(new.get(m), _minus(old.get(m))) for m in {**old, **new}}
        for name, change in changes.items():
            self.by_task[(task, name)] = _plus(self.by_task.get((task, name)), change)
            if family is not None:
                named = (family_key(family, task), name)
                self.by_family[named] = _plus(self.by_family.get(named), change)
            self.by_model[name] = _plus(self.by_model.get(name), change)


def family_key(family: str, task: str) -> str:
    """Family statistics are kept per task too, because a prompt family with no system prompt
    and no tools is shared by every request of an app, whatever its task."""
    return f"{family}/{task}"


def _plus(current: tuple[float, float] | None, change: tuple[float, float]) -> tuple[float, float]:
    total, n = current or (0.0, 0)
    return total + change[0], n + change[1]


def _minus(current: tuple[float, float] | None) -> tuple[float, float]:
    total, n = current or (0.0, 0)
    return -total, -n
