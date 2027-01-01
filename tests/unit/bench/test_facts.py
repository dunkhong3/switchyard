"""Docs whose numbers come from saved results (ADR 0031)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from switchyard.bench import docgen
from switchyard.bench.charts import Point, cost_quality_svg
from switchyard.bench.facts import TAUGHT_BY, DocError, flatten, hand_typed, load, render


def results(tmp_path: Path) -> Path:
    root = tmp_path / "docs" / "results"
    (root / "e1").mkdir(parents=True)
    points = [
        {"config": "routed", "concurrency": 1, "added_p50_ms": {"median": 0.8579}},
        {"config": "routed", "concurrency": 64, "added_p50_ms": {"median": 44.03}},
    ]
    summary = {
        "experiment": "e1",
        "status": "dry_run",
        "hardware": "a laptop",
        "metrics": {"points": points},
    }
    (root / "e1" / "summary.json").write_text(json.dumps(summary))
    return root


def test_a_template_fills_each_placeholder_from_a_saved_result(tmp_path: Path) -> None:
    found = load(results(tmp_path))
    text = render(
        "On {{e1.hardware}} it added {{e1.metrics.points.routed.c1.added_p50_ms.median:.2f}} ms, "
        "and {{e1.metrics.points.routed.c64.added_p50_ms.median:.0f}} ms with "
        "{{e1.metrics.points.routed.c64.concurrency}} in flight, at levels of {{derived.e1.levels}}.",
        found,
    )
    assert (
        text == "On a laptop it added 0.86 ms, and 44 ms with 64 in flight, at levels of 1 and 64."
    )
    assert (
        render("{{x:pct1}} {{x:cents2}} {{y:negpts0}}", {"x": 0.2345, "y": -0.14})
        == "23.4% 23.45 14"
    )


def test_an_unknown_name_or_a_fraction_without_a_format_stops_the_render() -> None:
    with pytest.raises(DocError, match=r"no saved result gives e9\.nothing"):
        render("{{e9.nothing}}", {})
    with pytest.raises(DocError, match="must name a format"):
        render("{{x}}", {"x": 0.5})
    # A mermaid hexagon is not a placeholder.
    assert render('G1{{"Gate 1"}}', {}) == 'G1{{"Gate 1"}}'


def test_rows_are_named_by_the_field_that_names_them() -> None:
    out: dict[str, object] = {}
    flatten({"rows": [{"variant": "utility", "load": 1.5, "share": 0.9}, [7]]}, "e8", out)
    assert out == {
        "e8.rows.utility.load150.variant": "utility",
        "e8.rows.utility.load150.load": 1.5,
        "e8.rows.utility.load150.share": 0.9,
        "e8.rows.1.0": 7,
    }


def test_hand_typed_finds_numbers_outside_placeholders_code_and_names() -> None:
    template = (
        "It took {{e1.x:.1f}} ms on 2026-12-11 with `n=3` in ADR 0031 and section 14.5, "
        "on Claude Haiku 5.5 and E4B (`src/a.py`, lines 1–9) with a 95% interval, but 17 ms here."
    )
    assert hand_typed(template) == ["17"]


def test_the_chart_draws_the_same_bytes_for_the_same_points() -> None:
    points = [
        Point("balanced", 0.0005, 0.92, 0.85, 0.96),
        Point("frontier", 0.049, 0.86, 0.77, 0.92),
    ]
    svg = cost_quality_svg(points, "title", "cost", "quality")
    assert svg == cost_quality_svg(points, "title", "cost", "quality")
    assert svg.startswith("<svg")
    assert "balanced" in svg
    assert "frontier" in svg


def test_render_all_writes_each_output_then_finds_nothing_stale(tmp_path: Path) -> None:
    results(tmp_path)
    (tmp_path / "docs" / "templates").mkdir(parents=True)
    (tmp_path / "docs" / "templates" / "README.md").write_text("On {{e1.hardware}}.\n")
    assert docgen.render_all(tmp_path) == [Path("README.md")]
    assert (tmp_path / "README.md").read_text() == docgen.notice("README.md") + "On a laptop.\n"
    assert docgen.render_all(tmp_path, check=True) == []
    (tmp_path / "README.md").write_text("edited by hand\n")
    assert docgen.render_all(tmp_path, check=True) == [Path("README.md")]


def e7_hard(root: Path) -> None:
    rate = {"value": 0.5, "low": 0.2, "high": 0.8}
    arms = [
        {"arm": "always_frontier", "tasks": 4, "cost_usd": 1.0, "success_rate": rate},
        {"arm": "always_cheap", "tasks": 4, "cost_usd": 0.02, "success_rate": rate},
    ]
    (root / "e7").mkdir(parents=True)
    summary = {"experiment": "e7", "status": "measured", "metrics": {"arms": arms, "tasks": 4}}
    (root / "e7" / "summary.json").write_text(json.dumps(summary))


def test_each_arm_of_an_agent_experiment_has_its_cost_per_task(tmp_path: Path) -> None:
    root = results(tmp_path)
    e7_hard(root)
    facts = load(root)
    assert facts["derived.e7.always_frontier.cost_per_task_usd"] == pytest.approx(0.25)
    assert facts["derived.e7.always_cheap.cost_per_task_usd"] == pytest.approx(0.005)


def test_a_run_that_kept_its_tiers_apart_says_what_a_task_of_each_cost(tmp_path: Path) -> None:
    root = results(tmp_path)
    e7_hard(root)
    folder = root / "e7-mixed"
    folder.mkdir()
    tiers = {"5": {"tasks": 40, "cost_usd": 0.04}, "6": {"tasks": 20, "cost_usd": 0.4}}
    arms = [
        {"arm": "economy", "tasks": 60, "cost_usd": 0.44, "by_level": tiers},
        # Runs from before the tiers had a cost of their own say only how many tasks each solved.
        {"arm": "balanced", "tasks": 60, "cost_usd": 0.6, "by_level": {"5": {"tasks": 40}}},
    ]
    summary = {"experiment": "e7", "metrics": {"tasks": 60, "arms": arms}}
    (folder / "summary.json").write_text(json.dumps(summary))
    facts = load(root)
    assert facts["derived.e7-mixed.economy.level_5.cost_per_task_usd"] == pytest.approx(0.001)
    assert facts["derived.e7-mixed.economy.level_6.cost_per_task_usd"] == pytest.approx(0.02)
    assert not any(k.startswith("derived.e7-mixed.balanced.level") for k in facts)


def test_what_taught_the_router_is_every_session_of_the_arms_that_did(tmp_path: Path) -> None:
    root = tmp_path / "results"
    for folder, taught in TAUGHT_BY.items():
        (root / folder).mkdir(parents=True)
        arms = [{"arm": arm, "tasks": 20, "cost_usd": 0.5} for arm in (*taught, "cascade")]
        summary = {"experiment": "e7", "metrics": {"tasks": 20, "arms": arms}}
        (root / folder / "summary.json").write_text(json.dumps(summary))
    facts = load(root)
    assert facts["derived.learning.sessions"] == 200
    assert facts["derived.learning.cost_usd"] == pytest.approx(5.0)
    assert not any(k.startswith("derived.learning.earned_back_after") for k in facts)
    # A router that saves a cent a task on the best single model needs 500 tasks to save 5 dollars.
    arms = [
        {"arm": arm, "tasks": 60, "cost_usd": 60 * each}
        for arm, each in (("one", 0.02), ("economy", 0.01), ("balanced", 0.03))
    ]
    routed = [{"arm": "economy", "saved": 0.5}, {"arm": "balanced", "saved": -0.5}]
    judged = {"arm": "one", "model": "one", "routed": routed}
    summary = {"experiment": "e7", "metrics": {"tasks": 60, "arms": arms, "verdict": judged}}
    (root / "e7-m32").mkdir()
    (root / "e7-m32" / "summary.json").write_text(json.dumps(summary))
    facts = load(root)
    assert facts["derived.learning.earned_back_after.economy"] == 500
    assert "derived.learning.earned_back_after.balanced" not in facts
    (root / "e7-m32-haiku" / "summary.json").unlink()
    assert "derived.learning.cost_usd" not in load(root)


def test_an_arm_that_stopped_early_costs_what_its_own_tasks_did(tmp_path: Path) -> None:
    # Regression: every arm's cost was divided by the run's tasks, so an arm that its budget
    # stopped halfway looked half as dear as it was.
    folder = results(tmp_path) / "e7-stopped"
    folder.mkdir()
    arms = [
        {"arm": "always_frontier", "tasks": 2, "cost_usd": 0.5},
        {"arm": "always_cheap", "tasks": 4, "cost_usd": 0.02},
        {"arm": "balanced", "tasks": 0, "cost_usd": 0},
    ]
    summary = {"experiment": "e7", "metrics": {"tasks": 4, "arms": arms}}
    (folder / "summary.json").write_text(json.dumps(summary))
    facts = load(folder.parent)
    assert facts["derived.e7-stopped.always_frontier.cost_per_task_usd"] == pytest.approx(0.25)
    assert facts["derived.e7-stopped.always_cheap.cost_per_task_usd"] == pytest.approx(0.005)
    assert "derived.e7-stopped.balanced.cost_per_task_usd" not in facts


def test_an_arm_says_what_it_cost_beside_another_on_the_tasks_both_played(tmp_path: Path) -> None:
    def pair(mine: int, theirs: int, cost: float, other: float) -> dict[str, Any]:
        return {
            "tasks": 10,
            "this_passed": mine,
            "other_passed": theirs,
            "this_cost_usd": cost,
            "other_cost_usd": other,
        }

    folder = results(tmp_path) / "e7-paired"
    folder.mkdir()
    paired = {"always_cheap": pair(10, 4, 2.0, 0.05), "always_frontier": pair(10, 10, 2.0, 2.5)}
    arms = [
        {"arm": "escalation", "tasks": 40, "cost_usd": 8.0, "paired": paired},
        # Runs saved before E7 compared costs, and arms on free fakes, have nothing to say.
        {"arm": "cascade", "tasks": 40, "cost_usd": 4.0, "paired": {"always_cheap": {"p": 1.0}}},
    ]
    (folder / "summary.json").write_text(
        json.dumps({"experiment": "e7", "metrics": {"tasks": 40, "arms": arms}})
    )
    facts = load(folder.parent)
    name = "derived.e7-paired.escalation.against."
    assert facts[name + "always_frontier.saved"] == pytest.approx(0.2)
    assert facts[name + "always_frontier.times"] == pytest.approx(0.8)
    assert facts[name + "always_frontier.other_cost_per_task_usd"] == pytest.approx(0.25)
    # Equal on success, so there is no extra task to price.
    assert name + "always_frontier.extra_success_usd" not in facts
    assert facts[name + "always_cheap.extra_success_usd"] == pytest.approx(1.95 / 6)
    assert facts["derived.e7-paired.escalation.cost_per_task_usd"] == pytest.approx(0.2)
    assert not any(k.startswith("derived.e7-paired.cascade.against") for k in facts)


def test_pairs_that_stand_beside_the_arms_belong_to_the_one_that_routes(tmp_path: Path) -> None:
    folder = results(tmp_path) / "tau-bench"
    folder.mkdir()
    pair = {"tasks": 10, "this_passed": 8, "other_passed": 8, "p": 1.0}
    metrics = {
        "tasks": 10,
        "arms": [
            {"arm": "big", "alone": "big", "tasks": 10, "cost_usd": 2.0},
            {"arm": "economy", "models": ["big"], "tasks": 10, "cost_usd": 0.5},
        ],
        "paired": {"big": {**pair, "this_cost_usd": 0.5, "other_cost_usd": 2.0}},
    }
    (folder / "summary.json").write_text(
        json.dumps({"experiment": "tau-bench", "metrics": metrics})
    )
    facts = load(folder.parent)
    assert facts["derived.tau-bench.economy.against.big.saved"] == pytest.approx(0.75)
    assert not any(k.startswith("derived.tau-bench.big.against") for k in facts)


def test_a_model_that_played_both_halves_of_tau_bench_is_counted_over_the_whole(
    tmp_path: Path,
) -> None:
    root = results(tmp_path)
    halves = {
        "tau-bench-learn": [("luna", 10, 8, 0.1), ("haiku", 10, 6, 0.2)],
        "tau-bench": [("luna", 10, 7, 0.3), ("economy", 10, 9, 0.4)],
    }
    for folder, arms in halves.items():
        assert not any(k.startswith("derived.tau-bench-halves") for k in load(root))
        (root / folder).mkdir()
        rows = [dict(zip(("arm", "tasks", "passed", "cost_usd"), arm, strict=True)) for arm in arms]
        (root / folder / "summary.json").write_text(
            json.dumps({"experiment": "tau-bench", "metrics": {"tasks": 10, "arms": rows}})
        )
    facts = load(root)
    assert facts["derived.tau-bench-halves.luna.tasks"] == 20
    assert facts["derived.tau-bench-halves.luna.passed"] == 15
    assert facts["derived.tau-bench-halves.luna.cost_per_task_usd"] == pytest.approx(0.02)
    # An arm that played one half only, as the router did, has nothing to say about the whole.
    assert {k.split(".")[2] for k in facts if k.startswith("derived.tau-bench-halves")} == {"luna"}


def test_the_e7_chart_draws_tasks_solved_when_the_run_has_agentloop_arms(tmp_path: Path) -> None:
    root = results(tmp_path)
    e7_hard(root)
    svg = docgen.e7_chart(root)
    assert svg is not None
    assert "hard agent work alone" in svg
    assert "share of tasks solved" in svg
    # An arm that played one model carries that model's name rather than the arm's.
    summary = json.loads((root / "e7" / "summary.json").read_text())
    summary["metrics"]["arms"][0]["alone"] = "openai/gpt-6.1-terra"
    (root / "e7" / "summary.json").write_text(json.dumps(summary))
    named = docgen.e7_chart(root)
    assert named is not None
    assert "GPT-6.1 Terra" in named
    assert docgen.ALONE in named
    assert docgen.ROUTED in named


def test_the_saving_grows_with_the_easy_work_and_a_rule_by_hand_is_worked_out_beside_it(
    tmp_path: Path,
) -> None:
    def tier(cost: float, passed: int, tasks: int) -> dict[str, float]:
        return {"cost_usd": cost, "passed": passed, "tasks": tasks, "low": 0.5, "high": 1.0}

    def arm(name: str, easy: dict[str, float], hard: dict[str, float]) -> dict[str, object]:
        tasks = easy["tasks"] + hard["tasks"]
        rate = {"value": (easy["passed"] + hard["passed"]) / tasks, "low": 0.5, "high": 1.0}
        return {
            "arm": name,
            "tasks": tasks,
            "cost_usd": easy["cost_usd"] + hard["cost_usd"],
            "success_rate": rate,
            "by_level": {"5": easy, "6": hard},
        }

    arms = [
        arm("openai/gpt-6.1-terra", tier(0.40, 40, 40), tier(0.40, 20, 20)),
        arm("openai/gpt-6-luna", tier(0.04, 39, 40), tier(0.06, 11, 20)),
        arm("economy", tier(0.10, 40, 40), tier(0.40, 20, 20)),
    ]
    folder = tmp_path / "docs" / "results" / "e7-m32"
    folder.mkdir(parents=True)
    metrics = {"tasks": 60, "arms": arms, "verdict": {"arm": "openai/gpt-6.1-terra", "routed": []}}
    (folder / "summary.json").write_text(json.dumps({"experiment": "e7", "metrics": metrics}))
    facts = load(folder.parent)
    # A hard task costs both two cents, and an easy one costs Terra one cent and the router a
    # quarter of that, so half and half comes to 1.125 cents against 1.5.
    assert facts["derived.mix.saved.none.saved"] == pytest.approx(0.0)
    assert facts["derived.mix.saved.half.saved"] == pytest.approx(0.25)
    assert facts["derived.mix.saved.all.saved"] == pytest.approx(0.75)
    assert facts["derived.mix.by_hand.passed"] == 59
    assert facts["derived.mix.by_hand.cost_per_task_usd"] == pytest.approx(0.44 / 60)
    assert (
        docgen.mix_table(facts)[-1]
        == "| Saved against GPT-6.1 Terra | 0% | 11% | 25% | 37% | 75% |"
    )
    svg = docgen.mixed_chart(folder.parent)
    assert svg is not None
    assert "a mix of easy and hard agent work" in svg
    # Without the runs of its own tiers there is nothing to work out.
    del metrics["arms"][2]["by_level"]
    (folder / "summary.json").write_text(json.dumps({"experiment": "e7", "metrics": metrics}))
    assert not any(name.startswith("derived.mix") for name in load(folder.parent))
