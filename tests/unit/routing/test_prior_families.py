from __future__ import annotations

import random
from datetime import UTC, date, datetime, timedelta

import pytest

from support.catalog import entry
from switchyard.core.clock import utc_iso
from switchyard.core.config import PriorConfig
from switchyard.routing.predictors.base import LabelStats, SessionLabels
from switchyard.routing.predictors.prior import PriorPredictor, ruled_prior

# How the router counted until v1.0.0, when it also forgot nothing.
RELEASED = PriorConfig(
    count="request", family_min=20, family_certainty="task", max_labels=None, max_age_days=None
)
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


def _put(
    stats: LabelStats,
    session: str,
    labels: dict[str, tuple[float, int]],
    steps: dict[str, int] | None = None,
) -> None:
    stats.put(session, "tool_step", "role", SessionLabels(labels, steps or {}))


def test_a_session_that_is_counted_again_takes_the_place_of_what_it_counted_for() -> None:
    stats = LabelStats()
    _label(stats, "role", 1.0, "s")
    _label(stats, "role", 0.0, "s")
    assert stats.by_model["fake/a"] == (0.5, 1)
    _put(stats, "s", {"fake/a": (2.0, 2)})
    assert stats.by_model == {"fake/a": (1.0, 1)}
    # A model that the session no longer counts for is left without a trace.
    _put(stats, "s", {"fake/b": (0.0, 1)})
    assert stats.by_model == {"fake/b": (0.0, 1)}
    assert stats.by_family == {("role/tool_step", "fake/b"): (0.0, 1)}
    assert stats.by_task == {("tool_step", "fake/b"): (0.0, 1)}


def test_the_sums_are_the_same_whatever_the_order_of_the_labels() -> None:
    """Regression test, since the sums were floats that a replaced label was subtracted from, so a
    gateway that kept running differed from one that restarted in their last digits."""
    rng = random.Random(1)
    sessions = {
        f"s{n}": {"fake/a": (rng.random(), 1), "fake/b": (rng.random(), rng.randint(1, 6))}
        for n in range(60)
    }
    once = LabelStats()
    for name, labels in sessions.items():
        _put(once, name, labels)
    again = LabelStats()
    for _ in range(3):
        for name in rng.sample(sorted(sessions), len(sessions)):
            _put(again, name, {"fake/a": (rng.random(), 1)})
    for name in rng.sample(sorted(sessions), len(sessions)):
        _put(again, name, sessions[name])
    assert once.by_model == again.by_model
    assert once.by_family == again.by_family
    assert once.by_task == again.by_task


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
        assert prior.estimate("fake/a", "tool_step", "easy").lcb() > 0.9
    assert found["released"] > 0.95
    assert found["now"] < 0.75


def test_a_family_is_only_as_certain_as_its_own_record() -> None:
    """Regression test, since a family's estimate had the certainty of every label of its task,
    so four sessions of one role looked as sure as hundreds."""
    keeps = PriorConfig(max_labels=None)
    borrowed = PriorConfig(max_labels=None, family_certainty="task")
    stds: dict[str, float] = {}
    for name, rule in (("own", keeps), ("task", borrowed)):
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
    role, another = (prior.estimate("fake/a", "tool_step", f) for f in ("role", "another"))
    assert (role.mean, role.std, role.support) == (another.mean, another.std, another.support)
    # They prove nothing yet, but each is a failure that a trial of the model counts.
    assert (role.own, role.failures) == (0.0, 2.0)
    _label(prior.stats, "role", 0.0, "s2")
    ours, others = (prior.estimate("fake/a", "tool_step", f).mean for f in ("role", "another"))
    assert ours < others


def test_a_session_s_label_is_shared_by_the_models_that_served_it() -> None:
    """Regression test, since each model that served a session got a whole label for it, so a cheap
    one that answered a single step was credited with the work of the one that did the rest."""
    stats = LabelStats()

    def step(model: str, label: float, count: int = 1) -> None:
        for _ in range(count):
            stats.add(model=model, task="tool_step", family="role", label=label, session="s")

    step("fake/a", 1.0)
    assert stats.by_model == {"fake/a": (1.0, 1.0)}
    step("fake/b", 1.0, 9)
    assert stats.by_model["fake/a"] == pytest.approx((0.1, 0.1))
    assert stats.by_model["fake/b"] == pytest.approx((0.9, 0.9))
    assert stats.by_family[("role/tool_step", "fake/a")] == pytest.approx((0.1, 0.1))
    assert stats.by_task[("tool_step", "fake/b")] == pytest.approx((0.9, 0.9))


def test_a_label_on_one_step_does_not_credit_its_model_with_the_others() -> None:
    """Regression test for a client that labels only a session's last step."""
    stats = LabelStats()
    _put(stats, "s", {"fake/b": (1.0, 1)}, {"fake/a": 9, "fake/b": 1})
    assert stats.by_model == {"fake/b": pytest.approx((0.1, 0.1))}
    # A model that answered every step has the whole label, however many steps are labelled.
    _put(stats, "s", {"fake/b": (0.0, 1)}, {"fake/b": 4})
    assert stats.by_model == {"fake/b": (0.0, 1.0)}


def test_two_labels_on_one_step_are_still_one_step() -> None:
    """Regression test, since a model's part of a session grew with its labels, so a step that a
    verifier and a judge both labelled counted as two."""
    stats = LabelStats()
    _put(stats, "s", {"fake/a": (1.0, 2)}, {"fake/a": 1, "fake/b": 4})
    assert stats.by_model == {"fake/a": pytest.approx((0.1, 0.2))}


def test_a_role_s_record_counts_once_its_parts_add_up_to_a_session() -> None:
    prior = ruled_prior(ENTRIES, PriorConfig())
    asks = ("fake/a", "tool_step", "role")
    before = prior.estimate(*asks)
    for n in range(10):
        for model, steps in (("fake/a", 1), ("fake/b", 9)):
            for _ in range(steps):
                prior.stats.add(
                    model=model, task="tool_step", family="role", label=0.0, session=f"s{n}"
                )
        if n == 0:
            # A tenth of a session is no record of the role yet, only a word on the task.
            found, other = prior.estimate(*asks), prior.estimate("fake/a", "tool_step", "another")
            assert (found.mean, found.std, found.own) == (other.mean, other.std, 0.0)
            assert found.failures == pytest.approx(0.1)
    assert prior.estimate(*asks).mean < prior.estimate("fake/a", "tool_step", "another").mean
    assert prior.estimate(*asks).support == pytest.approx(1.0)
    assert prior.estimate(*asks).mean < before.mean


def test_an_estimate_says_what_the_role_itself_has_shown() -> None:
    prior = ruled_prior(ENTRIES, PriorConfig())
    for n, label in enumerate((1.0, 0.0, 1.0)):
        _label(prior.stats, "role", label, f"s{n}")
    found = prior.estimate("fake/a", "tool_step", "role")
    assert (found.own, found.failures) == (3.0, 1.0)
    # Another role learns from the task's labels, but it has none of its own.
    other = prior.estimate("fake/a", "tool_step", "another")
    assert other.support == 3.0
    assert (other.own, other.failures) == (0.0, 0.0)
    # Without a prompt family the task is all that the labels are about.
    whole = prior.estimate("fake/a", "tool_step", None)
    assert (whole.own, whole.failures) == (3.0, 1.0)


def _dated(stats: LabelStats, n: int, model: str, label: float, role: str = "role") -> None:
    """A session of one model on the n-th day of a January that is long enough."""
    at = utc_iso(datetime(2026, 1, 1, 12, tzinfo=UTC) + timedelta(days=n))
    stats.add(model=model, task="tool_step", family=role, label=label, session=f"{role}-{n}", at=at)


def test_only_a_model_s_last_labels_on_a_role_count_in_every_sum() -> None:
    """Regression test for the flaw of v1.2.1, in which a model that had done a role well for long
    kept it long after it got worse, because its old labels outweighed the new ones (ADR 0054)."""
    stats = LabelStats(max_labels=3)
    for n in range(10):
        _dated(stats, n, "fake/a", 1.0)
    _dated(stats, 0, "fake/a", 1.0, "another")
    _dated(stats, 0, "fake/b", 0.0)
    for n in range(10, 12):
        _dated(stats, n, "fake/a", 0.0)
    assert stats.by_family == {
        ("role/tool_step", "fake/a"): (1.0, 3),
        ("another/tool_step", "fake/a"): (1.0, 1),
        ("role/tool_step", "fake/b"): (0.0, 1),
    }
    assert stats.by_task[("tool_step", "fake/a")] == stats.by_model["fake/a"] == (2.0, 4)
    # A label on an older answer than those three comes too late to count.
    _dated(stats, 5, "fake/a", 0.0)
    assert stats.by_family[("role/tool_step", "fake/a")] == (1.0, 3)


def test_a_label_lapses_as_its_last_day_ends_and_one_without_a_time_never_does() -> None:
    stats = LabelStats(max_labels=2, max_age_days=90)
    _label(stats, "role", 1.0, "undated")
    _dated(stats, 0, "fake/a", 0.0)
    stats.lapse(date(2026, 4, 1))
    assert stats.by_model == {"fake/a": (1.0, 2)}
    stats.lapse(date(2026, 4, 2))
    assert stats.by_model == {"fake/a": (1.0, 1)}
    # A label that was too old already when it came does not count at all.
    _dated(stats, 0, "fake/a", 0.0)
    assert stats.by_model == {"fake/a": (1.0, 1)}
    # The one without a time is the first to make room for newer ones.
    for n in (100, 101):
        _dated(stats, n, "fake/a", 0.0)
    assert stats.by_model == {"fake/a": (0.0, 2)}
    LabelStats().lapse(date(2026, 4, 2))


def test_what_is_forgotten_depends_on_the_labels_and_not_on_their_order() -> None:
    """The sums of a random run, in which sessions go on and are counted again, are those of the
    last labels of each role that are young enough, worked out here from all of them at once."""
    rng = random.Random(7)
    now = begin = datetime(2026, 1, 1, tzinfo=UTC)
    stats, told = LabelStats(max_labels=5, max_age_days=10), dict[tuple[str, str], SessionLabels]()
    for hour in range(0, 24 * 40, 2):
        now = begin + timedelta(hours=hour)
        stats.lapse(now.date())
        # A session that goes on is counted again, and one that was forgotten may come back.
        key = (f"s{rng.randint(hour // 12, hour // 12 + 9)}", rng.choice(("role", "another")))
        labels = {m: (rng.random(), 1) for m in rng.sample(("fake/a", "fake/b", "fake/c"), 2)}
        before = told.get(key)
        at = max(utc_iso(now - timedelta(hours=rng.randint(0, 72))), before.at if before else "")
        told[key] = SessionLabels({**(before.labels if before else {}), **labels}, at=at)
        stats.put(key[0], "tool_step", key[1], told[key])
    since, expected = (now.date() - timedelta(days=10)).isoformat(), dict[str, float]()
    for role in ("role", "another"):
        for model in ("fake/a", "fake/b", "fake/c"):
            of = [(x.at, s, x) for (s, r), x in told.items() if r == role and model in x.labels]
            last = sorted((at, s, x.parts()[model]) for at, s, x in of if at >= since)[-5:]
            expected[model] = expected.get(model, 0.0) + sum(n for _, _, (_, n) in last)
            total = sum(t for _, _, (t, _) in last)
            assert stats.by_family[(f"{role}/tool_step", model)][0] == pytest.approx(total)
    assert {m: n for m, (_, n) in stats.by_model.items()} == pytest.approx(expected)
