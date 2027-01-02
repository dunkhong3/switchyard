"""What every quality predictor returns and the label counts the prior one reads (design section 7.5)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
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
    """One session's labels on one role, as their sum and number by the model that each is for, and
    how many of its steps each model answered, whether or not a step has a label."""

    labels: Mapping[str, tuple[float, int]]
    steps: Mapping[str, int] = field(default_factory=lambda: dict[str, int]())
    # When the last labelled answer was asked for, in UTC as the ledger writes it.
    at: str = ""

    def parts(self) -> dict[str, tuple[float, float]]:
        """The one label that these count for, by model. Each labelled model has the part of the
        session that it answered, with the mean of its own labels, so none is credited with the
        steps of another, and one that answered every step has the whole label. Where the steps are
        not known, each label stands for one."""
        own = {m: self.steps.get(m, 0) or n for m, (_, n) in self.labels.items()}
        everything = sum({**self.steps, **own}.values())
        shares = {m: n / everything for m, n in own.items()}
        return {m: (total / n * shares[m], shares[m]) for m, (total, n) in self.labels.items()}


# A label in the small whole parts that its sums are kept in, because whole numbers add up to the
# same in any order, where floats do not.
WHOLE = 1 << 60


class Sums[K](dict[K, tuple[float, float]]):
    """The sum and the number of the labels behind each key, which forgets a key without any."""

    def __init__(self) -> None:
        super().__init__()
        self._whole: dict[K, tuple[int, int]] = {}

    def move(self, key: K, total: int, n: int) -> None:
        """Add a label in whole parts, or take it back when they are negative."""
        was = self._whole.get(key, (0, 0))
        now = (was[0] + total, was[1] + n)
        if now[1] == 0:
            self._whole.pop(key, None)
            self.pop(key, None)
        else:
            self._whole[key] = now
            self[key] = (now[0] / WHOLE, now[1] / WHOLE)


@dataclass
class _Counted:
    """What a session counts for on one role, by model and in whole parts."""

    found: SessionLabels
    parts: dict[str, tuple[int, int]]


@dataclass
class LabelStats:
    """Sums of acceptance labels, each between 0 and 1, by task, by role and by model, where a role
    is a prompt family on one task.

    The steps of an agent's session usually share one outcome, such as a task
    that was solved or not, so with `per_session` the labels of a session on
    one role count as a single label, which the models that served the session
    share by the steps each of them answered (ADR 0044). A label without a
    session counts on its own.

    A model may get worse or better, so only its recent labels count, which are
    its last `max_labels` on each role, and none that is older than
    `max_age_days` (ADR 0054). A label that is forgotten leaves all three sums
    at once. A limit of None forgets nothing, and a label without a time is
    older than any that has one but never lapses.

    What the sums come to depends on which labels there are and never on the
    order in which they arrived, so a gateway that reads them from its ledger
    has the same as one that kept running.
    """

    per_session: bool = True
    max_labels: int | None = None
    max_age_days: int | None = None
    by_task: Sums[tuple[str, str]] = field(default_factory=lambda: Sums[tuple[str, str]]())
    by_family: Sums[tuple[str, str]] = field(default_factory=lambda: Sums[tuple[str, str]]())
    by_model: Sums[str] = field(default_factory=lambda: Sums[str]())

    # What each session counts for, by its name, its task and its prompt family, and the sessions
    # that still count for a model, by task, prompt family and model, with the time of each.
    _counted: dict[tuple[str, str, str | None], _Counted] = field(
        default_factory=lambda: dict[tuple[str, str, str | None], _Counted]()
    )
    _recent: dict[tuple[str, str | None, str], dict[str, str]] = field(
        default_factory=lambda: dict[tuple[str, str | None, str], dict[str, str]]()
    )
    _unnamed: int = 0
    _today: date | None = None
    _since: str = ""

    def add(
        self,
        *,
        model: str,
        task: str,
        family: str | None,
        label: float,
        session: str | None = None,
        at: str = "",
    ) -> None:
        """Count one more label of a session, on an answer asked for `at`."""
        if not 0.0 <= label <= 1.0:
            raise ValueError("labels are acceptance scores between 0 and 1")
        if session is None or not self.per_session:
            self._unnamed += 1
            session = f"#{self._unnamed}"
        before = self._counted.get((session, task, family))
        labels = dict(before.found.labels) if before else {}
        total, n = labels.get(model, (0.0, 0))
        labels[model] = (total + label, n + 1)
        last = max(at, before.found.at if before else "")
        self.put(session, task, family, SessionLabels(labels, at=last))

    def put(self, session: str, task: str, family: str | None, found: SessionLabels) -> None:
        """Let a session count on a role for these labels, in place of what it counted for before."""
        key = (session, task, family)
        self._drop(key)
        if found.at and found.at < self._since:
            return
        parts = {m: (round(t * WHOLE), round(n * WHOLE)) for m, (t, n) in found.parts().items()}
        self._counted[key] = _Counted(found, parts)
        for model, (total, n) in list(parts.items()):
            self._move(task, family, model, total, n)
            recent = self._recent.setdefault((task, family, model), {})
            recent[session] = found.at
            if self.max_labels is not None and len(recent) > self.max_labels:
                # Two of the same millisecond go by their names, which are the same after a restart.
                oldest = min(recent, key=lambda s: (recent[s], s))
                self._forget((oldest, task, family), model)

    def sessions(self, family: str) -> float:
        """How many sessions of a prompt family still count, on any task and for any model."""
        found = (
            self.by_family.get((family_key(family, t), m), (0.0, 0.0)) for t, m in self.by_task
        )
        return sum(n for _, n in found)

    def lapse(self, today: date) -> None:
        """Forget what is too old on this day, in UTC. It goes by whole days, so that what is left
        does not depend on the hour at which a gateway started."""
        if self.max_age_days is None or today == self._today:
            return
        self._today = today
        self._since = (today - timedelta(days=self.max_age_days)).isoformat()
        old = [k for k, c in self._counted.items() if c.found.at and c.found.at < self._since]
        for key in old:
            self._drop(key)

    def _drop(self, key: tuple[str, str, str | None]) -> None:
        """Forget all that a session counts for on a role, if it counts."""
        if key in self._counted:
            for model in list(self._counted[key].parts):
                self._forget(key, model)

    def _forget(self, key: tuple[str, str, str | None], model: str) -> None:
        """Take a session's label back from one of the models that share it."""
        session, task, family = key
        parts, recent = self._counted[key].parts, self._recent[(task, family, model)]
        total, n = parts.pop(model)
        self._move(task, family, model, -total, -n)
        del recent[session]
        if not recent:
            del self._recent[(task, family, model)]
        if not parts:
            del self._counted[key]

    def _move(self, task: str, family: str | None, model: str, total: int, n: int) -> None:
        self.by_task.move((task, model), total, n)
        if family is not None:
            self.by_family.move((family_key(family, task), model), total, n)
        self.by_model.move(model, total, n)


def family_key(family: str, task: str) -> str:
    """Family statistics are kept per task too, because a prompt family with no system prompt
    and no tools is shared by every request of an app, whatever its task."""
    return f"{family}/{task}"
