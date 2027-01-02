"""Which changes of a role's model mean that the model got worse (ADR 0054), decided by the real router,
and when an app has too many roles that were never seen before (ADR 0056)."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

from support.requests import request, user
from support.routing import candidate, decision_input
from switchyard.core.config import PolicyConfig, PriorConfig, ServingConfig
from switchyard.core.snapshot import Snapshot
from switchyard.execution import roles
from switchyard.execution.roles import (
    LAST,
    MAX_DAYS,
    MOST_NEW,
    PROVED_FROM,
    Left,
    NewRoleWatch,
    RoleWatch,
)
from switchyard.routing.constraints import Limits
from switchyard.routing.engine import Router
from switchyard.routing.predictors.prior import ruled_prior
from switchyard.routing.tasks import TaskClassifier

CHEAP, DEAR, FREE = "fake/mini", "fake/pro", "fake/local"
SNAP = Snapshot(taken_at="2026-11-30T00:00:00Z", lambda_=40.0)


class Install:
    """Two hosted models and a free local one, a router that learns from labels, and its watch."""

    def __init__(self) -> None:
        self.models = [
            candidate(CHEAP, input_per_mtok=0.1, output_per_mtok=0.5, tiers=[]),
            candidate(DEAR, input_per_mtok=3.0, output_per_mtok=15.0),
            candidate(FREE, local=True, input_per_mtok=0.0, output_per_mtok=0.0, tiers=[]),
        ]
        guesses = {CHEAP: 0.75, DEAR: 0.95, FREE: 0.50}
        for c in self.models:
            c.entry.quality_prior.update({"default": guesses[c.model]})
        self.prior = ruled_prior({c.model: c.entry for c in self.models}, PriorConfig())
        self.router = Router(classifier=TaskClassifier(), predictor=self.prior)
        self.watch = RoleWatch()
        self.sessions = 0

    def label(self, model: str, *solved: bool, role: str = "You are a clerk.") -> None:
        family = self.decide(role=role).features.prompt_family
        for each in solved:
            self.sessions += 1
            self.prior.stats.add(
                model=model,
                task="qa",
                family=family,
                label=float(each),
                session=f"s{self.sessions}",
                at="2026-11-30T00:00:00.000Z",
            )

    def decide(self, role: str = "You are a clerk.", **kw: Any) -> Any:
        asks = {"task_hint": "qa", "floor": 0.85, "serving": ServingConfig(), **kw}
        req = request(user("Where is my parcel?"), system=role)
        policy = PolicyConfig(type="economy")
        return self.router.decide(decision_input(req, self.models, policy=policy, **asks), SNAP)

    def begin(self, **kw: Any) -> tuple[str, Left | None]:
        """A new session of the role, which is the model that the policy picks and any report."""
        found = self.decide(**kw)
        family = found.features.prompt_family
        told = self.watch.observe("desk", found, lambda m: self.prior.record(m, "qa", family), "t")
        return found.pick, told


def test_a_role_that_leaves_a_model_which_got_worse_is_reported_once() -> None:
    install = Install()
    install.label(CHEAP, *[True] * 40)
    assert install.begin() == (CHEAP, None)
    failures = 0
    while (begun := install.begin()) == (CHEAP, None):
        install.label(CHEAP, False)
        failures += 1
    pick, told = begun
    assert (pick, failures) == (DEAR, 6)
    assert told is not None
    assert (told.app, told.task, told.model, told.now) == ("desk", "qa", CHEAP, DEAR)
    # Only the last thirty labels count, so the forty good sessions before do not show.
    assert (told.solved, told.sessions) == (24, 30)
    assert install.begin() == (DEAR, None)
    assert list(install.watch.left) == [told]


def test_a_model_that_was_only_lucky_has_not_got_worse() -> None:
    """A new install gives a role to a model that it knows little of, whose first sessions say as
    little, so this would report what the router only learns."""
    install = Install()
    install.label(CHEAP, *[True] * (PROVED_FROM - 1))
    assert install.begin() == (CHEAP, None)
    install.label(CHEAP, *[False] * 6)
    assert install.begin() == (DEAR, None)


def test_a_role_that_moves_for_another_reason_is_not_reported() -> None:
    install = Install()
    install.label(CHEAP, *[True] * 27, False, False)
    assert install.begin() == (CHEAP, None)
    install.label(CHEAP, False)
    # The cheap model is out for this request alone.
    assert install.begin(limits=Limits(app_models=(DEAR,))) == (DEAR, None)
    # A request asks for more than the role does, and then the app itself does.
    assert install.begin(floor=0.95, floor_source="request") == (DEAR, None)
    assert install.begin(floor=0.95) == (DEAR, None)
    assert install.begin() == (CHEAP, None)
    # A free model proves itself, and the cheap one is not to blame for that.
    install.label(FREE, *[True] * 20)
    assert install.begin() == (FREE, None)
    assert not install.watch.left
    # The role is now on the free model, whose own failures are reported like any other's.
    install.label(FREE, *[False] * 10)
    pick, told = install.begin()
    assert pick == CHEAP
    assert told is not None
    assert (told.model, told.solved, told.sessions) == (FREE, 20, 30)


def test_labels_that_lapse_are_not_failures() -> None:
    install = Install()
    install.label(FREE, *[True] * 20, False)
    assert install.begin() == (FREE, None)
    install.prior.stats.lapse(date(2027, 6, 1))
    assert install.begin() == (DEAR, None)
    assert not install.watch.left


def test_what_the_watch_remembers_is_saved_and_has_a_limit(monkeypatch: Any) -> None:
    install = Install()
    install.label(CHEAP, *[True] * 30)
    install.begin()
    install.label(CHEAP, *[False] * 10)
    install.begin()
    install.label(DEAR, *[True] * 10)
    install.begin()
    saved = json.dumps(install.watch.saved())
    assert json.loads(saved)["left"]
    assert json.loads(saved)["on"]
    again = RoleWatch()
    again.restore(json.loads(saved))
    assert json.dumps(again.saved()) == saved
    assert (again.on, again.left) == (install.watch.on, install.watch.left)
    monkeypatch.setattr(roles, "MAX_ROLES", 2)
    for n in range(3):
        role = f"You are clerk {'abc'[n]}."
        install.label(CHEAP, *[True] * 30, role=role)
        assert install.begin(role=role) == (CHEAP, None)
    assert len(install.watch.on) == 2


def test_an_app_is_reported_once_a_day_while_most_of_its_sessions_have_a_new_role() -> None:
    watch = NewRoleWatch()
    told = [watch.observe("shop", f"s{n}", True, "2027-01-02") for n in range(LAST + MOST_NEW + 20)]
    # On a new install every role is new, so the first sessions say nothing.
    first = LAST + MOST_NEW
    assert [n for n, x in enumerate(told) if x is not None] == [first]
    assert told[first] == MOST_NEW + 1
    assert watch.too_many() == {"shop": 45}
    assert watch.observe("shop", "next day", True, "2027-01-03") == 46
    # A day that is over keeps the most that it came to.
    assert watch.too_many_on("2027-01-02") == {"shop": 45}
    assert watch.too_many_on("2027-01-01") == {}
    for n in range(LAST):
        assert watch.observe("shop", f"known{n}", False, "2027-01-04") is None or n == 0
    assert watch.too_many() == {}
    assert watch.too_many_on("2027-01-04") == {"shop": 46}


def test_half_of_the_sessions_is_not_too_many_and_other_apps_do_not_count() -> None:
    watch = NewRoleWatch()
    for n in range(4 * LAST):
        assert watch.observe("shop", f"s{n}", n % 2 == 0, "2027-01-02") is None
        assert watch.observe("bank", f"s{n}", False, "2027-01-02") is None
    assert watch.apps["shop"].new == MOST_NEW
    assert watch.apps["bank"].new == 0


def test_a_session_counts_once_and_is_new_when_any_of_its_prompts_is() -> None:
    watch = NewRoleWatch()
    for n in range(LAST):
        watch.observe("shop", f"s{n}", True, "2027-01-02")
    for n in range(MOST_NEW + 1):
        for new in (False, True, False):
            told = watch.observe("shop", f"later{n}", new, "2027-01-02")
            assert (told is not None) == (n == MOST_NEW and new)
    assert watch.apps["shop"].sessions == LAST + MOST_NEW + 1


def test_what_it_counted_outlives_a_restart_and_it_remembers_only_so_many_days() -> None:
    watch = NewRoleWatch()
    days = [f"day {n:03d}" for n in range(MAX_DAYS + 5)]
    for n in range(LAST + MOST_NEW):
        assert watch.observe("shop", f"s{n}", True, days[0]) is None
    again = NewRoleWatch()
    again.restore(json.loads(json.dumps(watch.saved())))
    assert again.observe("shop", "the next one", True, days[0]) == MOST_NEW + 1
    for day in days:
        again.observe("shop", "the same one", True, day)
    assert list(again.apps["shop"].days) == days[-MAX_DAYS:]
