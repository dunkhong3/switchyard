from __future__ import annotations

import pytest

from support.catalog import entry
from switchyard.core.config import PriorConfig
from switchyard.routing.predictors.base import LabelStats
from switchyard.routing.predictors.prior import PriorPredictor, ruled_prior

# How the router counted until v1.0.0.
RELEASED = PriorConfig(count="request", family_min=20, family_certainty="task")
ENTRIES = {"fake/a": entry(model="fake/a", quality_prior={"default": 0.75})}


def test_a_family_s_labels_on_one_task_do_not_move_another_task() -> None:
    """Regression test, since a family's labels were pooled over every task, and a family with
    no system prompt is shared by every request of an app."""
    stats = LabelStats()
    for _ in range(40):
        stats.add(model="fake/a", task="reason", family="shared", label=0.0)
    for _ in range(40):
        stats.add(model="fake/a", task="extract", family="shared", label=1.0)
    prior = PriorPredictor({"fake/a": entry(model="fake/a", quality_prior={"default": 0.5})}, stats)
    assert prior.estimate("fake/a", "extract", "shared").mean > 0.9
    assert prior.estimate("fake/a", "reason", "shared").mean < 0.1
    assert prior.estimate("fake/a", "extract", "shared").support == pytest.approx(40)


def _label(stats: LabelStats, family: str | None, label: float, session: str | None) -> None:
    stats.add(model="fake/a", task="tool_step", family=family, label=label, session=session)


def test_a_session_counts_once_however_many_of_its_steps_are_labelled() -> None:
    """Regression test, since every step counted on its own, so a session that ran for nine
    steps before it succeeded outweighed four that failed after two."""
    stats = LabelStats()
    for _ in range(9):
        _label(stats, "role", 1.0, "long")
    for n in range(4):
        for _ in range(2):
            _label(stats, "role", 0.0, f"short-{n}")
    assert stats.by_family[("role/tool_step", "fake/a")] == (1.0, 5)
    assert stats.by_task[("tool_step", "fake/a")] == (1.0, 5)
    assert stats.by_model["fake/a"] == (1.0, 5)
    # A label that belongs to no session has nothing to share its outcome with.
    _label(stats, "role", 1.0, None)
    _label(stats, "role", 1.0, None)
    assert stats.by_model["fake/a"] == (3.0, 7)


def test_a_session_s_one_label_is_the_mean_of_those_that_are_left() -> None:
    stats = LabelStats()
    _label(stats, "role", 1.0, "s")
    _label(stats, "role", 0.0, "s")
    assert stats.by_model["fake/a"] == (0.5, 1)
    stats.remove(model="fake/a", task="tool_step", family="role", label=0.0, session="s")
    assert stats.by_model["fake/a"] == (1.0, 1)
    stats.remove(model="fake/a", task="tool_step", family="role", label=1.0, session="s")
    assert stats.by_model["fake/a"] == (0.0, 0)
    assert stats.by_family[("role/tool_step", "fake/a")] == (0.0, 0)


def test_a_new_role_is_judged_by_its_own_first_session_and_not_by_easier_work() -> None:
    """Regression test, since a role with fewer than 20 labels was judged by every other role's
    record, so one that failed kept going to the model that did the easy ones well."""
    found: dict[str, float] = {}
    for name, rule in (("released", RELEASED), ("now", PriorConfig())):
        prior = ruled_prior(ENTRIES, rule)
        for n in range(300):
            _label(prior.stats, "easy", 1.0, f"easy-{n}")
        for _ in range(6):
            _label(prior.stats, "hard", 0.0, "hard-0")
        found[name] = prior.estimate("fake/a", "tool_step", "hard").lcb()
        assert prior.estimate("fake/a", "tool_step", "easy").lcb() > 0.95
    assert found["released"] > 0.95
    assert found["now"] < 0.75


def test_a_family_is_only_as_certain_as_its_own_record() -> None:
    """Regression test, since a family's estimate had the certainty of every label of its task,
    so four sessions of one role looked as sure as hundreds."""
    borrowed = PriorConfig(family_certainty="task")
    stds: dict[str, float] = {}
    for name, rule in (("own", PriorConfig()), ("task", borrowed)):
        prior = ruled_prior(ENTRIES, rule)
        for n in range(200):
            _label(prior.stats, "easy", float(n % 10 > 0), f"easy-{n}")
        for n in range(4):
            _label(prior.stats, "new", 1.0, f"new-{n}")
        found = prior.estimate("fake/a", "tool_step", "new")
        stds[name] = found.std
        assert found.support == (4 if name == "own" else 208)
    assert stds["own"] > 4 * stds["task"]


def test_the_rule_can_ask_for_more_of_a_family_s_labels_first() -> None:
    prior = ruled_prior(ENTRIES, PriorConfig(family_min=3))
    for n in range(2):
        _label(prior.stats, "role", 0.0, f"s{n}")
    assert prior.estimate("fake/a", "tool_step", "role") == prior.estimate(
        "fake/a", "tool_step", "another"
    )
    _label(prior.stats, "role", 0.0, "s2")
    ours, others = (prior.estimate("fake/a", "tool_step", f).mean for f in ("role", "another"))
    assert ours < others
