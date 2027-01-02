"""Reports what goes wrong with the roles of an app (design sections 7.2 and 7.5).

A role is one kind of prompt of one app, which is a prompt family on one task,
and the first report is of a role that leaves a model because the model got
worse (ADR 0054).
The policy picks a model for it anew with every session, so once a model's
recent labels get worse the role goes to another one, and nobody would know of
it without comparing the decisions. The `RoleWatch` class follows the policy's
own pick at the first request of each session, where nothing the session did
before has a say in it. It remembers the model that has proved itself on the
role, and when the policy could still pick that model but it is no longer even
likely to do well enough, and it has failures among the labels that count, the
role has left it because it got worse. A model that never proved itself has
not got worse, so what a new install learns about its models is not reported.

The second report is of an app whose roles the gateway can't recognize (ADR 0056).
The router learns for each role by itself, so it learns nothing from an app
whose prompts look like a new role every time. The `NewRoleWatch` class counts
how many of the last sessions of an app had a role never seen before, and says
so on each day on which that is more than half of them. What both classes
remember outlives a restart (`execution/state.py`).
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import astuple, dataclass, field
from typing import Any, NamedTuple

from switchyard.routing.engine import Decision
from switchyard.routing.predictors.prior import ROUNDING

# How many of the role's sessions a model must have behind it before its proof is more than luck,
# because even a model that fails half of them gets its first two or three right now and then.
PROVED_FROM = 5
# The most roles to remember, and the most reports to keep for the daily summaries.
MAX_ROLES = 2_000
MAX_LEFT = 500
# How many of an app's last sessions to count, the most of them that may have a role never seen
# before, and for how many days to remember that there were more.
LAST = 50
MOST_NEW = 25
MAX_DAYS = 90
# What an operator can do about it, which every report says.
NAME_THEM = (
    "name the role of each request in the x-switchyard-role header, with the same name in every "
    "session of that role"
)


class Role(NamedTuple):
    app: str
    # Everything but labels that decides whether a model does well enough, so that a canary or a
    # change of the config does not look like a model that got worse.
    rules: str
    task: str
    prompt_family: str | None


@dataclass(frozen=True)
class Left:
    """A role that left a model, and how many of its last sessions there the model had solved."""

    at: str
    app: str
    task: str
    prompt_family: str | None
    model: str
    solved: float
    sessions: float
    now: str


class RoleWatch:
    """The model that has proved itself on each role, and the roles that left such a model."""

    def __init__(self) -> None:
        self.on: OrderedDict[Role, str] = OrderedDict()
        self.left: deque[Left] = deque(maxlen=MAX_LEFT)

    def observe(
        self, app: str, decision: Decision, record: Callable[[str], tuple[float, float]], at: str
    ) -> Left | None:
        """Note the policy's pick for a role, and return the report when the role has just left a
        model that got worse. `record` says how many of the role's sessions that still count a
        model solved, and of how many."""
        pick, floor = decision.pick, decision.trace["floor"]
        if floor["source"] != "app" or not pick:
            # A request with a floor of its own says nothing of what the role asks for, and
            # neither does a session in trouble, for which the policy picks nothing.
            return None
        role = Role(
            app,
            f"{decision.policy_label} {decision.router_label} {floor['value']}",
            decision.features.task,
            decision.features.prompt_family,
        )
        found: Left | None = None
        was = self.on.get(role)
        if was is not None and was != pick and was in decision.backends.keys() - decision.able:
            del self.on[role]
            solved, sessions = record(was)
            if sessions - solved > ROUNDING:
                found = Left(at, app, role.task, role.prompt_family, was, solved, sessions, pick)
                self.left.append(found)
        if (
            self.on.get(role) != pick
            and pick in decision.proved
            and record(pick)[1] + ROUNDING >= PROVED_FROM
        ):
            self.on[role] = pick
            if len(self.on) > MAX_ROLES:
                self.on.popitem(last=False)
        return found

    def saved(self) -> dict[str, Any]:
        """All of it as plain lists, for the gateway's saved state."""
        return {
            "on": [[*role, model] for role, model in self.on.items()],
            "left": [list(astuple(x)) for x in self.left],
        }

    def restore(self, saved: dict[str, Any]) -> None:
        self.on = OrderedDict((Role(*role), model) for *role, model in saved["on"])
        self.left = deque((Left(*x) for x in saved["left"]), maxlen=MAX_LEFT)


@dataclass
class LastSessions:
    """The last sessions of an app, and whether each had a role never seen before."""

    sessions: int = 0
    last: dict[str, bool] = field(default_factory=lambda: dict[str, bool]())
    # The days on which more than half of them had one, with the most that it came to.
    days: dict[str, int] = field(default_factory=lambda: dict[str, int]())

    @property
    def new(self) -> int:
        return sum(self.last.values())


class NewRoleWatch:
    """The apps whose prompts look like a new role too often for the router to learn from them."""

    def __init__(self) -> None:
        self.apps: dict[str, LastSessions] = {}

    def observe(self, app: str, session: str, new: bool, day: str) -> int | None:
        """Note the role of a prompt that a session sends for the first time, and return how many of
        the last sessions had a new one when the day's first report of that is due."""
        seen = self.apps.setdefault(app, LastSessions())
        if session not in seen.last:
            seen.sessions += 1
            seen.last[session] = False
            if len(seen.last) > LAST:
                del seen.last[next(iter(seen.last))]
        # The first sessions of an app say nothing, because on a new install every role is new.
        if new and seen.sessions > LAST:
            seen.last[session] = True
        if seen.new <= MOST_NEW:
            return None
        first = day not in seen.days
        seen.days[day] = max(seen.new, seen.days.get(day, 0))
        if len(seen.days) > MAX_DAYS:
            del seen.days[next(iter(seen.days))]
        return seen.new if first else None

    def too_many(self) -> dict[str, int]:
        """How many of the last sessions had a new role, for each app where that is too many now."""
        return {app: n for app, x in sorted(self.apps.items()) if (n := x.new) > MOST_NEW}

    def too_many_on(self, day: str) -> dict[str, int]:
        """The same for a day that is over, by the most that it came to."""
        return {app: x.days[day] for app, x in sorted(self.apps.items()) if day in x.days}

    def saved(self) -> dict[str, Any]:
        return {app: [x.sessions, [*x.last.items()], x.days] for app, x in self.apps.items()}

    def restore(self, saved: dict[str, Any]) -> None:
        self.apps = {
            app: LastSessions(sessions, dict(last), dict(days))
            for app, (sessions, last, days) in saved.items()
        }
