from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from switchyard.agentloop.hard import hard_tasks
from switchyard.agentloop.variants import variants
from switchyard.bench.cold_start import (
    EASY,
    FABLE,
    FIRST,
    HARD,
    RULES,
    SINGLE,
    SITUATIONS,
    TAU_SESSIONS,
    Install,
    beats,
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
LUNA, SOL, ASTRA = "openai/gpt-6-luna", "openai/gpt-6.2-sol", "openai/gpt-6.2-astra"


def _run(
    tmp_path: Path, *names: str, draws: int = 2, workers: int = 1, where: tuple[str, ...] = ()
) -> dict[str, Any]:
    rules = {name: RULES[name] for name in names}
    return run_cold_start(
        CATALOG,
        RESULTS,
        TASKS,
        rules=rules,
        situations={name: SITUATIONS[name] for name in where},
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


def test_the_rule_overspends_when_no_model_reaches_the_floor_or_a_cheaper_one_comes_late(
    tmp_path: Path,
) -> None:
    """The two situations that a review of v1.2.0 found, played before the rule changed (M39)."""
    m = _run(tmp_path, "serve", "serve_try", draws=4, where=tuple(SITUATIONS))["metrics"]
    found = {s["situation"]: {r["rule"]: r for r in s["rules"]} for s in m["situations"]}
    assert set(found) == set(SITUATIONS)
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


def test_the_defaults_are_the_rule_that_the_replay_chose() -> None:
    """ADR 0049. Everybody gets the rule without trials, and an app that opts in the one with."""
    app, router = AppConfig(), RouterConfig()
    for name, epsilon in (("serve", 0.0), ("serve_try", app.exploration.epsilon)):
        rule = RULES[name]
        assert (rule.policy, rule.floor) == (app.policy, app.quality_floor)
        assert (rule.serving, rule.epsilon) == (router.serving, epsilon)
        assert not rule.any_trial
        assert not rule.ends_serving
    assert RULES["serve_try"].max_failures == app.exploration.max_failures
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
    names, late = ("serve", "serve_try"), ("late_key",)
    summary = _run(tmp_path / "one", *names, where=late)
    assert _run(tmp_path / "two", *names, workers=2, where=late)["metrics"] == summary["metrics"]
    # Regression: the page is rendered from the saved file, which sorts every mapping by name, so
    # its rules stood in the order of the alphabet and its curve began with session 100.
    block = "\n".join(cold_start_block(json.loads(json.dumps(summary, sort_keys=True))))
    assert "300 sessions, 200 of them from 5 easy roles and 100 from a hard one" in block
    assert "GPT-6.1 Terra alone solved" in block
    assert "| own labels, with trials | economy | 0.85 | " in block
    assert "| Sessions so far | 50 | 100 | " in block
    rows = [x for x in block.splitlines() if x.startswith("| own labels")]
    assert ["without" in x for x in rows] == [True, False, True, False]
    row = rows[-1]
    assert row.count("|") == 14
    assert row in report_markdown(summary)
    assert "the first 60 sessions, which are not counted" in block
    assert block.splitlines()[-2:] == report_markdown(summary).splitlines()[-2:]
    row = block.splitlines()[-1]
    assert row.startswith("| An OpenAI key joins an Anthropic one after 60 sessions | own labels,")
    found: dict[str, Any] = {}
    flatten(summary["metrics"], "cold-start", found)
    assert found["cold-start.rules.serve.beats_single"] == 0.0
    assert found["cold-start.situations.late_key.rules.serve.times_single"] > 3


def test_beating_one_model_takes_the_saving_and_the_quality() -> None:
    assert beats(0.80, 12, 1.0, 2)
    assert not beats(0.81, 0, 1.0, 2)
    assert not beats(0.10, 13, 1.0, 2)


def test_the_replay_needs_the_mix_it_is_about(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must be 300"):
        run_cold_start(CATALOG, RESULTS, TASKS[:200], draws=1, workers=1, root=tmp_path)
