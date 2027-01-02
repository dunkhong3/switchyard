from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from switchyard.agentloop.hard import hard_tasks
from switchyard.agentloop.variants import variants
from switchyard.bench.cold_start import (
    CHANGED,
    CHANGES,
    COMPARED,
    EASY,
    FABLE,
    FADES,
    FIRST,
    HARD,
    LUNA,
    RULES,
    SINGLE,
    SITUATIONS,
    TAU_SESSIONS,
    Ended,
    Install,
    beats,
    fading_checks,
    failures_until_left,
    read_records,
    run_cold_start,
    tau_records,
)
from switchyard.bench.facts import flatten
from switchyard.bench.publish import cold_start_block, report_markdown
from switchyard.core.config import AppConfig, RouterConfig
from switchyard.cost.catalog import load_catalog
from switchyard.routing.engine import decision_cost

CATALOG = load_catalog("catalog/models.yaml")
RESULTS = Path("docs/results")
TASKS = [*variants(200, 1), *hard_tasks(100, 2001, 5)]
SOL, ASTRA = "openai/gpt-6.2-sol", "openai/gpt-6.2-astra"


def _run(
    tmp_path: Path,
    *names: str,
    draws: int = 2,
    workers: int = 1,
    where: tuple[str, ...] = (),
    after: tuple[str, ...] = (),
) -> dict[str, Any]:
    rules = {name: RULES[name] for name in names}
    return run_cold_start(
        CATALOG,
        RESULTS,
        TASKS,
        rules=rules,
        situations={name: SITUATIONS[name] for name in where},
        changes={name: CHANGES[name] for name in after},
        prompts={},
        draws=draws,
        workers=workers,
        root=tmp_path,
    )


def test_only_an_install_that_tries_models_learns_to_serve_a_cheap_one(tmp_path: Path) -> None:
    m = _run(tmp_path, "released", "serve", "serve_try", draws=4)["metrics"]
    released, serve, tries = m["rules"]
    # The rule of v1.1.0 sends every session to the model with the highest guess, for good.
    assert released["next"]["served_by"][EASY] == {FABLE: 1.0}
    # Without trials the first model to earn a role keeps it, which is what one model alone does.
    assert serve["next"]["served_by"][EASY] == {SINGLE: 1.0}
    assert serve["first"]["tried"] == 0
    assert serve["beats_single"] == 0.0
    # With them the easy roles end up with the cheapest model and the hard one keeps its own.
    assert tries["next"]["served_by"][EASY][LUNA] > 0.9
    assert tries["next"]["served_by"][HARD][SINGLE] > 0.9
    assert tries["next"]["cost_per_session_usd"] < 0.7 * m["single"]["cost_per_session_usd"]
    assert 0 < tries["first"]["tried"] < 0.1 * FIRST


def test_the_prior_counting_as_proof_keeps_a_dear_model_and_a_limit_ends_the_right_one(
    tmp_path: Path,
) -> None:
    """The owner's two traps. A guess that clears a lower floor starts every role at a price that
    labels never asked for, and a limit on failures that also binds the serving model ends the
    right one, because it serves the most sessions."""
    m = _run(tmp_path, "serve_try_75", "guess_counts", "serve_try", "ends_serving", draws=6)
    rules = {r["rule"]: r for r in m["metrics"]["rules"]}
    first = {name: r["first"]["cost_per_session_usd"] for name, r in rules.items()}
    assert first["guess_counts"] > 1.3 * first["serve_try_75"]
    assert rules["guess_counts"]["first"]["served_by"][EASY]["anthropic/claude-opus-5-5"] > 0
    assert "anthropic/claude-opus-5-5" not in rules["serve_try_75"]["first"]["served_by"][EASY]
    late = {name: r["next"]["served_by"][HARD].get(SINGLE, 0.0) for name, r in rules.items()}
    assert late["ends_serving"] < 0.8 < late["serve_try"]


REVIEWED = tuple(name for name, s in SITUATIONS.items() if s.reviewed)


def _by_rule(metrics: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    return {s["situation"]: {r["rule"]: r for r in s["rules"]} for s in metrics["situations"]}


def test_the_rule_of_v1_2_0_overspends_in_two_situations_and_the_default_in_none(
    tmp_path: Path,
) -> None:
    """Regression test for what a review of v1.2.0 found, which is work on which no model reaches
    the floor and a cheaper model that comes after a dearer one has proved itself (M39)."""
    names = (*COMPARED[0], *COMPARED[-1])
    m = _run(tmp_path, *names, draws=4, where=REVIEWED)["metrics"]
    found = _by_rule(m)
    assert REVIEWED == ("no_model_75", "no_model_80", "late_key", "old_ledger")
    # The default meets every limit that the owner set, and the rule of v1.2.0 misses each cost.
    assert len(m["checks"]) == 16
    assert [c["check"] for c in m["checks"] if not c["met"]] == []
    for name in REVIEWED:
        for rule, limit in (("serve", 1.1), ("serve_try", 1.0)):
            assert found[name][rule]["times_single"] > limit
    for name in ("no_model_75", "no_model_80"):
        # The dearer models solve about as much as Terra, and the router climbs to them all the same.
        assert found[name]["serve"]["times_single"] > 2.5
        assert found[name]["serve_try"]["times_single"] > 1.5
        assert abs(found[name]["serve"]["points_fewer"]) < 8
    # A model that has proved itself goes ahead of any that is only likely, whatever it costs.
    assert found["late_key"]["serve"]["times_single"] == pytest.approx(3.8, abs=0.1)
    assert found["late_key"]["serve_try"]["times_single"] > 1.2
    assert found["old_ledger"]["serve"]["times_single"] > 17
    assert found["old_ledger"]["serve"]["served_by"][EASY] == {FABLE: 1.0}


def test_the_default_gives_up_better_dearer_models_unless_the_app_names_one(
    tmp_path: Path,
) -> None:
    """The price of the rule, which is that no guess leads to a model dearer than the reference,
    and what it keeps that a floor which drops at once would give away (ADR 0053)."""
    where = tuple(name for name, s in SITUATIONS.items() if not s.reviewed)
    m = _run(tmp_path, "serve", "at_once", "cheapest", draws=3, where=where)["metrics"]
    found = _by_rule(m)
    assert m["checks"] == []
    better, named, proved = (found[name] for name in where)
    # The dearer models solve 95% where Terra solves 75%, which only a climb by guesses finds out.
    assert better["serve"]["points_fewer"] < -14
    assert better["cheapest"]["points_fewer"] > -6
    assert better["cheapest"]["times_single"] < 1
    # An app that names Sonnet as its reference has the router go as far as Sonnet's price.
    assert named["cheapest"]["points_fewer"] < -14
    assert FABLE not in named["cheapest"]["served_by"]["retail"]
    # Where Sonnet has shown already that it is good enough, the app keeps what its floor asks for.
    assert proved["cheapest"]["points_fewer"] < -10 < -6 < proved["at_once"]["points_fewer"]


def test_the_records_on_tau_bench_pool_both_halves_and_assume_the_dearer_models() -> None:
    loop = read_records(RESULTS)
    records = tau_records(RESULTS, CATALOG, loop, 0.80)
    terra = records[SINGLE]
    assert {d: (r.solved, r.tasks) for d, r in terra.items()} == {
        "airline": (40, 50),
        "retail": (36, 50),
        "telecom": (37, 50),
    }
    assert not any(r.assumed for r in [*terra.values(), *records[LUNA].values()])
    # Sol costs beside Terra what it did on AgentLoop's hard tasks, and Astra, which never played
    # them, what its list price says.
    dearer = loop[SOL][HARD].session_usd / loop[SINGLE][HARD].session_usd
    for domain, played in terra.items():
        assert records[SOL][domain].session_usd == pytest.approx(dearer * played.session_usd)
        assert records[ASTRA][domain].session_usd == pytest.approx(8 * played.session_usd)
        assert (records[FABLE][domain].rate, records[FABLE][domain].assumed) == (0.80, True)
    install = Install.on_tau(CATALOG, records)
    assert (len(install.roles), len(install.mix)) == (3, 3 * TAU_SESSIONS)


def test_what_comes_before_a_situation_teaches_the_router_and_is_not_counted() -> None:
    fresh = Install.of(CATALOG, read_records(RESULTS), TASKS)
    late = fresh.after(SITUATIONS["late_key"])
    ended = late.play(RULES["serve_try"], 3, 40)
    assert len(ended) == len(late.alone(SINGLE, 3, 40)) == 40
    # What counts is what comes after the first 60 sessions, in the order that every rule sees.
    order = [fresh.roles[role][1] for role, _ in fresh.order(3, late.before + 40)]
    assert [e.level for e in ended] == order[late.before :]
    # With an Anthropic key alone it is Sonnet, its cheapest likely model, that proves itself.
    alone = replace(
        late, before=0, entries={m: e for m, e in late.entries.items() if "claude" in m}
    )
    assert {e.model for e in alone.play(RULES["serve"], 3, 60)} == {"anthropic/claude-sonnet-5-5"}


def _after(metrics: dict[str, Any], rule: str) -> dict[str, dict[str, Any]]:
    """What the sessions after each change came to under one rule."""
    return {
        c["change"]: next(r for r in c["rules"] if r["rule"] == rule) for c in metrics["changes"]
    }


def test_the_longer_a_model_did_well_the_longer_it_keeps_a_role_that_it_fails(
    tmp_path: Path,
) -> None:
    """What a review of v1.2.1 found, which is that a label counted for ever (ADR 0054)."""
    names = ("worse_300_0", "worse_1500_0", "better")
    found = _after(_run(tmp_path, "cheapest_try", after=names)["metrics"], "cheapest_try")
    assert found["worse_300_0"]["left"]["median"] >= 8
    # After 1,500 good sessions no role leaves in its next 40, so two in three sessions fail.
    assert found["worse_1500_0"]["left"]["median"] > 40
    assert found["worse_1500_0"]["soon"]["failed"] > 190
    # Two failures bar a model for good, whatever it can do by now.
    assert found["better"]["serves"] == {"first_half": 0.0, "second_half": 0.0}


def test_a_role_leaves_a_worse_model_soon_whatever_came_before(tmp_path: Path) -> None:
    """Regression test for the flaw of v1.2.1 (ADR 0054)."""
    names = ("worse_300_70", "worse_1500_0", "worse_1500_70", "better")
    found = _after(_run(tmp_path, "fading_try", after=names)["metrics"], "fading_try")
    for name in names[:-1]:
        assert found[name]["left"]["median"] <= 7
        assert found[name]["left"]["stayed"] == 0
    # Once its old failures have lapsed, a model that has become good serves the role.
    assert found["better"]["left"] is None
    assert found["better"]["serves"]["second_half"] > 0.9


def _change(name: str, *rules: dict[str, Any], **of: Any) -> dict[str, Any]:
    told = [{"rule": rule, "left": None, **r} for rule, r in zip(CHANGED, rules, strict=True)]
    return {"change": name, "says": name, "solves": None, "cheap": None, **of, "rules": told}


def test_the_limits_on_forgetting_are_those_that_the_owner_set() -> None:
    def fresh(cost_usd: float, failed: float) -> dict[str, Any]:
        return {"cost_per_session_usd": cost_usd, "failed": failed}

    found = fading_checks(
        [
            # A role that never leaves is not one that leaves late.
            _change("worse", {}, {"left": {"median": 7, "high": None}}, solves=0.7),
            _change("better", {}, {"serves": {"second_half": 0.5}}, solves=0.99),
            _change("nearly", fresh(1, 10), fresh(2, 99), cheap=0.88),
            _change("fresh", fresh(1, 10), fresh(1.02, 17)),
        ]
    )
    assert [(c["check"], c["value"], c["limit"], c["met"]) for c in found] == [
        ("worse_median", 7, 7.0, True),
        ("worse_high", None, 9.0, False),
        ("better_serves", 0.5, 0.5, True),
        ("fresh_cost", 1.02, 1.03, True),
        ("fresh_failed", 7, 6.0, False),
    ]


def test_the_sessions_of_an_install_have_a_time_and_old_labels_lapse() -> None:
    """A quiet install takes 90 days for the 450 sessions that a label counts for, and a busy one
    takes nine, so there only newer labels make an old one count no more."""
    fresh = Install.of(CATALOG, read_records(RESULTS), TASKS)
    assert (fresh.a_day, FADES.max_age_days) == (5, 90)
    young = replace(RULES["fading_try"], prior=FADES.model_copy(update={"max_labels": None}))
    better = CHANGES["better"].install(fresh)

    def late(install: Install) -> set[str]:
        ended = install.play(young, 2, 900)
        return {e.model for e in ended[600:] if e.level == HARD and not e.tried}

    assert late(better) == {LUNA}
    assert LUNA not in late(replace(better, a_day=50))


def test_a_change_moves_one_model_on_one_level_and_only_once_it_comes() -> None:
    fresh = Install.of(CATALOG, read_records(RESULTS), TASKS)
    worse = CHANGES["worse_300_50"].install(fresh)
    assert worse.before == 300
    assert worse.records == fresh.records
    assert worse.later is not None
    assert worse.later[LUNA][EASY].rate == 0.5
    was, now = fresh.records[LUNA][EASY], worse.later[LUNA][EASY]
    assert now.session_usd == pytest.approx(was.session_usd)
    assert now.step_usd == pytest.approx(was.step_usd)
    changed = {(m, x) for m in fresh.records for x in (EASY, HARD)} - {(LUNA, EASY)}
    assert all(worse.later[m][x] == fresh.records[m][x] for m, x in changed)
    nearly = CHANGES["nearly"].install(fresh)
    assert nearly.later is None
    # Haiku and Luna are the two that cost less than Terra.
    rates = {m: levels[EASY].rate for m, levels in nearly.records.items()}
    assert [m for m, rate in rates.items() if rate == 0.88] == ["anthropic/claude-haiku-5-5", LUNA]
    assert rates[SINGLE] == 1.0


def test_a_role_has_left_once_the_policy_itself_picks_another_model() -> None:
    def ended(role: str, pick: str, solved: bool, level: str = EASY) -> Ended:
        return Ended(pick, level, solved, 0.01, role=role, pick=pick)

    run = [
        ended("left", LUNA, False),
        ended("stayed", LUNA, False),
        ended("left", LUNA, True),
        ended("left", LUNA, False),
        ended("left", SINGLE, True),
        # What a role fails once it has left no longer counts, and neither does going back.
        ended("left", LUNA, False),
        ended("stayed", LUNA, True),
        ended("another's", SINGLE, False),
        ended("hard", LUNA, False, HARD),
    ]
    assert failures_until_left(run, EASY) == [2, None]


def test_the_defaults_are_the_rule_that_the_replay_chose() -> None:
    """ADR 0053 and M40. Everybody gets the rule without trials, and an app that opts in the one
    with them."""
    app, router = AppConfig(), RouterConfig()
    for name, epsilon in (("fading", 0.0), ("fading_try", app.exploration.epsilon)):
        rule = RULES[name]
        assert (rule.policy, rule.floor) == (app.policy, app.quality_floor)
        assert (rule.serving, rule.prior, rule.epsilon) == (router.serving, router.prior, epsilon)
        assert not rule.any_trial
        assert not rule.ends_serving
        assert not rule.drops_at_once
        assert rule.max_failures == app.exploration.max_failures
    assert app.reference_model is None
    assert not app.explore


def test_the_records_pool_every_run_a_model_played_alone() -> None:
    records = read_records(RESULTS)
    luna, terra = records[LUNA], records[SINGLE]
    # 40 tasks each in M32's teaching run, its test and AgentLoop's own run of the variants.
    assert (luna[EASY].solved, luna[EASY].tasks) == (119, 120)
    assert (terra[HARD].solved, terra[HARD].tasks) == (99, 100)
    # Fable never played the easy tasks, so its price there follows from its price on hard ones.
    fable = records[FABLE]
    assert fable[EASY].assumed
    assert not fable[HARD].assumed
    assert fable[EASY].rate == 1.0
    assert 0.4 < fable[EASY].session_usd / fable[HARD].session_usd < 0.6


def test_the_router_sees_the_price_that_a_step_really_had() -> None:
    install = Install.of(CATALOG, read_records(RESULTS), TASKS)
    assert [level for _, level in install.roles.values()].count(EASY) == 5
    for model, levels in install.records.items():
        entry = CATALOG.entries[model]
        output = entry.output_tokens_for("tool_step")
        for level, record in levels.items():
            seen = decision_cost(entry, False, install.tokens(model, level), output)
            # Sol answers with less than the catalog expects of it, so a step of it costs less
            # than the router's estimate of the output alone, and the replay cannot go lower.
            least = decision_cost(entry, False, 1, output)
            assert seen == pytest.approx(max(record.step_usd, least), rel=0.02)
            assert (least > record.step_usd) == model.endswith("sol")


def test_every_rule_meets_the_same_sessions_and_each_part_is_the_whole_mix() -> None:
    install = Install.of(CATALOG, read_records(RESULTS), TASKS)
    order = install.order(7, 2 * FIRST)
    assert order == install.order(7, 2 * FIRST) != install.order(8, 2 * FIRST)
    for part in (order[:FIRST], order[FIRST:]):
        assert sorted(role for role, _ in part) == sorted(install.mix)


def test_more_processes_change_nothing_and_the_tables_show_every_rule(tmp_path: Path) -> None:
    names, late = (*COMPARED[0], *COMPARED[-2], *COMPARED[-1]), ("late_key",)
    after = ("worse_300_70", "nearly")
    summary = _run(tmp_path / "one", *names, where=late, after=after)
    again = _run(tmp_path / "two", *names, workers=2, where=late, after=after)
    assert again["metrics"] == summary["metrics"]
    # Regression: the page is rendered from the saved file, which sorts every mapping by name, so
    # its rules stood in the order of the alphabet and its curve began with session 100.
    block = "\n".join(cold_start_block(json.loads(json.dumps(summary, sort_keys=True))))
    assert "300 sessions, 200 of them from 5 easy roles and 100 from a hard one" in block
    assert "GPT-6.1 Terra alone solved" in block
    assert "| the default, with trials | economy | 0.85 | " in block
    assert "| Sessions so far | 50 | 100 | " in block
    rows = [x for x in block.splitlines() if x.startswith("| the default")]
    assert ["without" in x for x in rows] == [True, False, True, False]
    report = report_markdown(summary)
    for change, cells in (
        ("GPT-6 Luna drops to 70% on the easy roles after 300 good sessions", 9),
        ("The cheap models solve 88% of the easy tasks", 9),
    ):
        [line] = [x for x in block.splitlines() if x.startswith(f"| {change} | the default")]
        assert line.count("|") == cells
        assert line in report
    row = rows[-1]
    assert row.count("|") == 14
    assert row in report
    assert "the first 60 sessions, which are not counted" in block
    situation = "| An OpenAI key joins an Anthropic one after 60 sessions |"
    rows = [x for x in block.splitlines() if x.startswith(situation)]
    assert [x.split(" | ")[1] for x in rows] == ["without", "with"]
    assert "3.8" in rows[0].split(" | ")[2]
    assert set(rows) <= set(report.splitlines())
    met, fading = len(summary["metrics"]["checks"]), summary["metrics"]["fading_checks"]
    assert (met, len(fading)) == (6, 2)
    assert f"The default meets {met} of these {met} limits." in block
    # Two draws have too few roles to say what the worst twentieth of them is.
    kept = sum(c["met"] for c in fading)
    assert f"The default meets {kept} of these 2 limits." in block
    assert report.count(" | yes |") == met + kept
    found: dict[str, Any] = {}
    flatten(summary["metrics"], "cold-start", found)
    assert found["cold-start.rules.serve.beats_single"] == 0.0
    assert found["cold-start.situations.late_key.rules.serve.times_single"] > 3
    assert found["cold-start.checks.late_key_fading_cost.met"] is True
    assert found["cold-start.fading_checks.worse_300_70_median.met"] is True
    assert found["cold-start.changes.worse_300_70.rules.cheapest_try.left.median"] > 9


def test_beating_one_model_takes_the_saving_and_the_quality() -> None:
    assert beats(0.80, 12, 1.0, 2)
    assert not beats(0.81, 0, 1.0, 2)
    assert not beats(0.10, 13, 1.0, 2)


def test_the_replay_needs_the_mix_it_is_about(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must be 300"):
        run_cold_start(CATALOG, RESULTS, TASKS[:200], draws=1, workers=1, root=tmp_path)
