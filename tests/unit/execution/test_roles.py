"""Which changes of a role's model mean that the model got worse (ADR 0054), decided by the real router."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

from support.requests import request, user
from support.routing import candidate, decision_input
from switchyard.core.config import PolicyConfig, PriorConfig, ServingConfig
from switchyard.core.snapshot import Snapshot
from switchyard.execution import roles
from switchyard.execution.roles import PROVED_FROM, Left, RoleWatch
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
