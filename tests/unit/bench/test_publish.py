"""Run folders, publishing and the generated README block (design section 15.2)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from switchyard.bench import gateway_bench, plots
from switchyard.bench.gateway_bench import (
    Fleet,
    aggregate,
    gateway_config,
    request_factory,
    stage_totals,
    trace_totals,
)
from switchyard.bench.publish import (
    PublishRefused,
    _against,
    alone,
    arms_table,
    e7_block,
    model_name,
    publish,
    readme_block,
    report_markdown,
    without_local_paths,
)
from switchyard.bench.runs import Run, missing_from_manifest
from switchyard.core.config_load import load_config
from switchyard.execution.audits import sampled

ENV = {"hardware": "Test CPU, 8 cores, 16 GiB, no NVIDIA GPU"}


def e1_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for repeat in range(3):
        for c in (1, 64):
            rows.append(
                {
                    "repeat": repeat,
                    "concurrency": c,
                    "config": "direct",
                    "p50_ms": 1.0 + c / 64,
                    "p99_ms": 2.0,
                    "requests_per_s": 1000.0 * (repeat + 1),
                    "errors": 0,
                }
            )
            rows.append(
                {
                    "repeat": repeat,
                    "concurrency": c,
                    "config": "pinned",
                    "p50_ms": 1.5 + c / 64 + repeat * 0.1,
                    "p99_ms": 3.0,
                    "requests_per_s": 500.0,
                    "cpu_ms_per_request": 0.4,
                    "stages_ms": {"route": 0.03},
                    "errors": 0,
                }
            )
    return rows


def finished(
    tmp_path: Path, experiment: str, status: str, metrics: dict[str, Any], dirty: bool = False
) -> Run:
    run = Run(
        experiment,
        root=tmp_path / "results",
        run_id=f"2026120{len(experiment)}T000000Z",
        git={"sha": "a" * 40, "dirty": dirty},
    )
    run.finish(status, metrics, environment_=ENV)  # type: ignore[arg-type]
    return run


def test_aggregate_gives_added_latency_with_its_range() -> None:
    metrics = aggregate(e1_rows())
    pinned_1 = next(
        p for p in metrics["points"] if p["config"] == "pinned" and p["concurrency"] == 1
    )
    assert pinned_1["added_p50_ms"] == {
        "median": pytest.approx(0.6),
        "min": pytest.approx(0.5),
        "max": pytest.approx(0.7),
    }
    assert pinned_1["cpu_ms_per_request"]["median"] == 0.4
    assert pinned_1["stages_ms"] == {"route": 0.03}
    direct = next(
        p for p in metrics["points"] if p["config"] == "direct" and p["concurrency"] == 64
    )
    assert "added_p50_ms" not in direct
    assert metrics["peak_requests_per_s"]["direct"] == 2000.0
    assert metrics["peak_requests_per_s"]["routed"] == 0.0


def test_stage_totals_read_the_overhead_histogram() -> None:
    text = "\n".join(
        [
            'switchyard_overhead_seconds_sum{stage="route"} 0.25',
            'switchyard_overhead_seconds_count{stage="route"} 100.0',
            'switchyard_overhead_seconds_bucket{stage="route",le="0.001"} 90.0',
            'switchyard_decision_seconds_sum{policy="x"} 1.0',
        ]
    )
    assert stage_totals(text) == {"route": (0.25, 100.0)}


def test_the_e1_gateways_audit_nothing(tmp_path: Path) -> None:
    # Regression: E1's gateways kept the default audit rate, so they tried to grade a share of
    # the answers with the default judge model, which no E1 config defines, and every attempt
    # failed with a warning while the gateway was being measured.
    path = gateway_config(tmp_path, "gw", "http://127.0.0.1:9", 9999, ledger=True)
    config = load_config(path, env={})
    assert config.evals.judge_audit_rate == 0.0
    assert not any(sampled(f"r{i}", config.seed, config.evals.judge_audit_rate) for i in range(500))


def test_the_e1_gateway_config_is_valid(tmp_path: Path) -> None:
    path = gateway_config(tmp_path, "gw", "http://127.0.0.1:9", 9999, ledger=False)
    config = load_config(path, env={})
    assert config.storage.ledger is False
    assert config.server.port == 9999
    assert config.telemetry.tracing.enabled is False
    traced = load_config(
        gateway_config(tmp_path, "gt", "http://127.0.0.1:9", 9998, ledger=True, tracing=True),
        env={},
    )
    assert traced.telemetry.tracing.enabled is True
    assert traced.telemetry.tracing.otlp_endpoint == "http://127.0.0.1:9/v1/traces"
    assert traced.telemetry.tracing.sample_ratio == 1.0
    assert traced.storage.ledger is True
    make = request_factory("fake/small", 7)
    assert make(1) != make(2)
    assert make(1) == request_factory("fake/small", 7)(1)


def test_a_run_starts_only_the_gateways_its_configs_use(tmp_path: Path) -> None:
    assert Fleet(tmp_path).needed() == ["gateway", "gateway_no_ledger", "gateway_traced"]
    assert Fleet(tmp_path, ("direct", "pinned", "routed")).needed() == ["gateway"]
    assert Fleet(tmp_path, ("routed_traced",)).needed() == ["gateway_traced"]
    assert Fleet(tmp_path, ("direct",)).needed() == []


def test_every_point_sends_prompts_of_its_own() -> None:
    seeds = {
        gateway_bench.point_seed(7, repeat, concurrency, config)
        for repeat in range(3)
        for concurrency in (1, 16, 64, 256)
        for config in gateway_bench.CONFIGS
    }
    assert len(seeds) == 3 * 4 * len(gateway_bench.CONFIGS)
    pinned = request_factory("fake/small", gateway_bench.point_seed(7, 0, 1, "pinned"))(0)
    routed = request_factory("switchyard/auto", gateway_bench.point_seed(7, 0, 1, "routed"))(0)
    assert pinned["messages"] != routed["messages"]
    assert gateway_bench.point_seed(7, 0, 1, "routed") == gateway_bench.point_seed(
        7, 0, 1, "routed"
    )


def test_a_point_waits_until_its_gateway_is_idle(monkeypatch: pytest.MonkeyPatch) -> None:
    readings = iter([10.0, 10.4, 10.8, 10.81, 10.81])
    monkeypatch.setattr(gateway_bench, "cpu_seconds", lambda pid: next(readings))
    monkeypatch.setattr(gateway_bench.time, "sleep", lambda s: None)
    assert gateway_bench.settle(1) is True
    assert next(readings) == 10.81
    busy = iter(float(i) for i in range(1000))
    monkeypatch.setattr(gateway_bench, "cpu_seconds", lambda pid: next(busy))
    clock = iter(float(i) for i in range(1000))
    monkeypatch.setattr(gateway_bench.time, "monotonic", lambda: next(clock))
    assert gateway_bench.settle(1, timeout_s=5) is False


def test_trace_totals_read_what_the_fake_upstream_took() -> None:
    text = "vllm:num_requests_running{x} 0\nfake_trace_exports_total 12\nfake_trace_export_bytes_total 3456\n"
    assert trace_totals(text) == {"exports": 12, "bytes": 3456}
    assert trace_totals("vllm:num_requests_running{x} 0\n") == {"exports": 0, "bytes": 0}


def test_a_run_writes_a_complete_manifest(tmp_path: Path) -> None:
    run = finished(tmp_path, "e1", "measured", aggregate(e1_rows()))
    manifest = json.loads((run.folder / "manifest.json").read_text())
    assert missing_from_manifest(manifest) == []
    assert manifest["environment"]["hardware"] == ENV["hardware"]
    summary = json.loads((run.folder / "summary.json").read_text())
    assert summary["status"] == "measured"
    assert missing_from_manifest({"git": {"sha": None, "dirty": None}, "environment": {}}) == [
        "experiment", "run_id", "command", "started_at", "finished_at", "status",
        "git.sha", "git.dirty", "environment.hardware",
    ]  # fmt: skip


def test_publishing_refuses_a_dirty_tree_or_an_incomplete_manifest(tmp_path: Path) -> None:
    dirty = finished(tmp_path, "e1", "measured", aggregate(e1_rows()), dirty=True)
    with pytest.raises(PublishRefused, match="uncommitted"):
        publish(dirty.folder, tmp_path / "docs")
    (dirty.folder / "manifest.json").write_text(json.dumps({"experiment": "e1"}))
    with pytest.raises(PublishRefused, match="lacks"):
        publish(dirty.folder, tmp_path / "docs")
    with pytest.raises(PublishRefused, match="no manifest"):
        publish(tmp_path, tmp_path / "docs")


def test_publishing_copies_the_summary_and_plots(tmp_path: Path) -> None:
    metrics = aggregate(e1_rows())
    run = finished(tmp_path, "e1", "measured", metrics)
    plots.e1_plot(metrics, run.folder / "overhead.png")
    (run.folder / "raw.jsonl").write_text("{}\n")
    copied = publish(run.folder, tmp_path / "docs")
    assert sorted(p.name for p in copied) == ["manifest.json", "overhead.png", "summary.json"]


def test_a_run_can_be_published_beside_its_experiments_current_run(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    current = finished(tmp_path / "now", "e1", "measured", aggregate(e1_rows()))
    publish(current.folder, docs)
    earlier = finished(tmp_path / "before", "e1", "measured", aggregate(e1_rows()))
    copied = publish(earlier.folder, docs, name="e1-before")
    assert {p.parent.name for p in copied} == {"e1-before"}
    assert (docs / "e1" / "summary.json").exists()
    kept = json.loads((docs / "e1-before" / "manifest.json").read_text())
    assert kept["experiment"] == "e1"


def test_the_readme_block_comes_from_the_summaries(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    for experiment, status, metrics in (
        (
            "e1",
            "measured",
            {
                **aggregate(e1_rows()),
                "embedding": {"measured": True, "model": "m", "ms": {"p50": 3.0, "p99": 5.5}},
            },
        ),
        ("e2", "dry_run", {"workloads": {}}),
    ):
        publish(finished(tmp_path, experiment, status, metrics).folder, docs)
    block = readme_block(docs)
    assert "| pinned | 0.60 |" in block
    assert "routed_traced" not in block
    assert "Embedding one routing text with `m` took 3.00 ms at p50 and 5.50 ms at p99." in block
    assert "| E2, local serving | not measured yet, because it needs an NVIDIA GPU (H3)" in block
    assert block.startswith("_Generated by `switchyard report docs`")


def test_the_results_page_lists_each_parity_case(tmp_path: Path) -> None:
    row = {
        "adapter": "anthropic",
        "case": "chat",
        "what": "a chat request",
        "model": "fake/large",
        "requests": 2,
        "identical": 2,
        "cache_breakpoints": 1,
        "cache_keys": 0,
        "streams": 0,
        "tool_results": 1,
    }
    metrics = {"identical": 2, "requests": 2, "cases": 1, "differing_cases": 0, "rows": [row]}
    docs = tmp_path / "docs"
    publish(finished(tmp_path, "parity", "measured", metrics).folder, docs)
    block = readme_block(docs)
    assert "**Parity, whether routing changes what reaches the model.** Measured in run" in block
    assert "and 2 of its 2 requests were the same byte for byte" in block
    assert "| anthropic | a chat request | 2 | 2 | 1 | 0 | 0 | 1 |" in block


def test_the_e7_table_shows_escalated_sessions_and_paired_tests(tmp_path: Path) -> None:
    def arm(name: str, passed: int, **extra: Any) -> dict[str, Any]:
        return {
            "arm": name,
            "tasks": 4,
            "passed": passed,
            "success_rate": {"value": passed / 4, "low": 0.1, "high": 0.9},
            "cost_usd": 0.4,
            "cost_per_success_usd": 0.4 / max(passed, 1),
            "escalations": 0,
            "steps": {"mean": 9.0},
            "seconds": {"mean": 30.0},
            "lease": {},
            **extra,
        }

    paired = {"always_cheap": {"tasks": 4, "this_only": 2, "other_only": 0, "p": 0.5}}
    metrics = {
        "tasks": 4,
        "skipped": {},
        "arms": [
            arm("escalation", 3, sessions_escalated=3, escalated_steps=12, paired=paired),
            arm("always_cheap", 1),
        ],
    }
    docs = tmp_path / "docs"
    publish(finished(tmp_path, "e7", "measured", metrics).folder, docs)
    block = readme_block(docs)
    assert (
        "| escalation | 4 | 75.0% [10.0%, 90.0%] | 0.1000 | 0.1333 | 0 | 3 | +2 / -0, p 0.500 | - |"
        in block
    )
    assert "| always_cheap | 4 | 25.0% [10.0%, 90.0%] | 0.1000 | 0.4000 | 0 | - | - | - |" in block


def test_e7_names_the_model_to_beat_and_sets_every_arm_beside_it(tmp_path: Path) -> None:
    def arm(name: str, passed: int, cost: float, tasks: int = 40, **extra: Any) -> dict[str, Any]:
        return {
            "arm": name,
            "tasks": tasks,
            "passed": passed,
            "success_rate": {"value": passed / tasks, "low": 0.5, "high": 1.0},
            "cost_usd": cost * tasks,
            "cost_per_success_usd": cost * tasks / passed,
            "escalations": 0,
            "steps": {"mean": 9.0},
            "seconds": {"mean": 30.0},
            "steps_by_model": {"a/claude-haiku-5-5": 90, "a/claude-opus-5-5": 80},
            "lease": {},
            **extra,
        }

    def beside(mine: float, theirs: float, tasks: int = 40) -> dict[str, Any]:
        costs = {"this_cost_usd": mine * tasks, "other_cost_usd": theirs * tasks}
        return {
            "b/gpt-6.1-terra": {"tasks": tasks, "this_only": 1, "other_only": 0, "p": 1.0, **costs}
        }

    runs = {
        "early": {"commit": "60c0c4e", "tasks": 15},
        "late": {"commit": "9c9e45d", "tasks": 25},
    }
    metrics = {
        "tasks": 40,
        "skipped": {},
        "to_beat": {"arm": "b/gpt-6.1-terra", "model": "b/gpt-6.1-terra", "bar": 38},
        "arms": [
            arm("cascade", 40, 0.1, paired=beside(0.1, 0.02), kept={"tasks": 40, "runs": runs}),
            arm(
                "always_frontier",
                21,
                0.3,
                tasks=21,
                alone="a/claude-fable-5-2",
                paired=beside(0.3, 0.02, 21),
                kept={"tasks": 21, "only": True, "runs": {"late": {**runs["late"], "tasks": 21}}},
            ),
            arm("b/gpt-6.1-terra", 39, 0.02, alone="b/gpt-6.1-terra"),
            arm("balanced", 22, 0.006, steps_by_model={"a/claude-haiku-5-5": 90}),
        ],
    }
    run = finished(tmp_path, "e7", "measured", metrics)
    docs = tmp_path / "docs"
    publish(run.folder, docs)
    block = readme_block(docs)
    assert "The model to beat is `b/gpt-6.1-terra`, which is the cheapest single model" in block
    assert "solved at least 38 of the 40 tasks" in block
    assert "| against always-frontier | against the model to beat |" in block
    assert "| cascade | 40 | 100.0% [50.0%, 100.0%] | 0.1000 | 0.1000 | 0 | - | - | - |" in block
    assert "| +1 / -0, p 1.000 |" in block
    assert "| b/gpt-6.1-terra alone | 40 |" in block
    assert "| always_frontier, a/claude-fable-5-2 alone | 21 |" in block
    assert (
        "The arm cascade counts 15 tasks that run `early` finished at commit `60c0c4e` and "
        "25 tasks that run `late` finished at commit `9c9e45d`." in block
    )
    assert "finished at commit `9c9e45d`, and no more were bought for it." in block
    table = arms_table(json.loads((run.folder / "summary.json").read_text()))
    assert table == [
        "| Played by | Tasks solved [95% interval] | Cents a task | Cost beside GPT-6.1 Terra's |",
        "|---|---|---|---|",
        "| 'balanced', which sent every step to Claude Haiku 5.5 | 22 of 40 [50%, 100%] | 0.60 | - |",
        "| GPT-6.1 Terra alone | 39 of 40 [50%, 100%] | 2.00 | the model to beat |",
        "| 'cascade', which moved between Claude Haiku 5.5 and Claude Opus 5.5 "
        "| 40 of 40 [50%, 100%] | 10.00 | 5.0 times |",
        "| Claude Fable 5.2 alone | 21 of 21 [50%, 100%] | 30.00 | 15.0 times, on 21 tasks |",
    ]


def test_the_table_of_a_run_that_mixed_two_tiers_shows_each_on_its_own() -> None:
    def arm(name: str, easy: int, hard: int, cost: float, **extra: Any) -> dict[str, Any]:
        def tier(passed: int, tasks: int, usd: float) -> dict[str, Any]:
            return {"tasks": tasks, "passed": passed, "low": 0.5, "high": 1.0, "cost_usd": usd}

        return {
            "arm": name,
            "tasks": 60,
            "passed": easy + hard,
            "success_rate": {"value": (easy + hard) / 60, "low": 0.5, "high": 1.0},
            "cost_usd": cost,
            "by_level": {"5": tier(easy, 40, cost / 4), "6": tier(hard, 20, 3 * cost / 4)},
            **extra,
        }

    pair = {"b/gpt-6.1-terra": {"tasks": 60, "this_cost_usd": 0.4, "other_cost_usd": 0.8}}
    steps = {"b/gpt-6-luna": 200, "b/gpt-6.1-terra": 300}
    metrics = {
        "tasks": 60,
        # The rule that judges the router names another rival than the rule of the older runs.
        "to_beat": {"arm": "a/claude-haiku-5-5", "model": "a/claude-haiku-5-5", "bar": 57},
        "verdict": {"arm": "b/gpt-6.1-terra", "model": "b/gpt-6.1-terra", "bar": 58},
        "arms": [
            arm("b/gpt-6.1-terra", 40, 19, 0.8, alone="b/gpt-6.1-terra"),
            arm("economy", 40, 18, 0.4, steps_by_model=steps, paired=pair),
        ],
    }
    assert arms_table({"metrics": metrics}) == [
        "| Played by | Tasks solved [95% interval] | Cents a task | Cost beside GPT-6.1 Terra's "
        "| On the easier tasks | On the hard tasks |",
        "|---|---|---|---|---|---|",
        "| 'economy', which moved between GPT-6 Luna and GPT-6.1 Terra | 58 of 60 [50%, 100%] "
        "| 0.67 | 0.5 times | 40 of 40 at 0.25 cents | 18 of 20 at 1.50 cents |",
        "| GPT-6.1 Terra alone | 59 of 60 [50%, 100%] | 1.33 | the model to beat "
        "| 40 of 40 at 0.50 cents | 19 of 20 at 3.00 cents |",
    ]


def test_an_arm_of_three_models_names_them_as_a_list() -> None:
    steps = {"a/claude-haiku-5-5": 15, "b/gpt-6-luna": 148, "b/gpt-6.1-terra": 162}
    row = {"arm": "economy", "tasks": 1, "passed": 1, "cost_usd": 0.01, "steps_by_model": steps}
    row["success_rate"] = {"value": 1.0, "low": 0.5, "high": 1.0}
    assert arms_table({"metrics": {"tasks": 1, "arms": [row]}})[-1].startswith(
        "| 'economy', which moved among Claude Haiku 5.5, GPT-6 Luna and GPT-6.1 Terra | 1 of 1 "
    )


def test_e7_says_whether_each_router_won_by_the_rule_it_was_given() -> None:
    arm = {
        "arm": "balanced",
        "tasks": 60,
        "passed": 59,
        "success_rate": {"value": 0.98, "low": 0.9, "high": 1.0},
        "cost_usd": 0.4,
        "cost_per_success_usd": 0.01,
        "escalations": 0,
    }
    judged = {
        "bar": 58,
        "fewer": 2,
        "saving": 0.25,
        "arm": "b/gpt-6.1-terra",
        "model": "b/gpt-6.1-terra",
        "routed": [
            {"arm": "balanced", "passed": 59, "saved": 0.4, "won": True},
            {"arm": "economy", "passed": 60, "saved": -0.1, "won": False},
        ],
    }
    summary = {
        "run_id": "r",
        "git_sha": "0123456789",
        "metrics": {"tasks": 60, "skipped": {}, "arms": [arm], "verdict": judged},
    }
    block = "\n".join(e7_block(summary))
    assert "when it solves at least 58 of the 60 tasks, which is 2 fewer than" in block
    assert "costs at least 25% less than the best single model" in block
    assert "is `b/gpt-6.1-terra` here. 'balanced' solved 59 and cost 40% less, so it won." in block
    assert "'economy' solved 60 and cost 10% more, so it did not win." in block
    del summary["metrics"]["verdict"]
    assert "A router wins" not in "\n".join(e7_block(summary))


def test_an_arm_that_pinned_one_model_is_that_model_alone_in_older_runs_too() -> None:
    steps = {"a/claude-haiku-5-5": 90}
    assert alone({"arm": "always_cheap", "steps_by_model": steps}) == "a/claude-haiku-5-5"
    assert alone({"arm": "x", "alone": "b/gpt-6-luna", "steps_by_model": {}}) == "b/gpt-6-luna"
    # A router that sent every step to one model still chose it at each of them.
    assert alone({"arm": "balanced", "steps_by_model": steps}) is None


@pytest.mark.parametrize(
    ("model", "name"),
    [
        ("anthropic/claude-haiku-5-5", "Claude Haiku 5.5"),
        ("openai/gpt-6.1-terra", "GPT-6.1 Terra"),
        ("openai/gpt-6-luna", "GPT-6 Luna"),
        ("local/gemma-4-e4b", "Gemma 4 E4B"),
        ("fake/small", "Small"),
    ],
)
def test_a_model_is_named_as_people_write_it(model: str, name: str) -> None:
    assert model_name(model) == name


@pytest.mark.parametrize(
    ("p", "shown"), [(3.1e-05, "p < 0.001"), (0.0312, "p 0.031"), (1.0, "p 1.000")]
)
def test_a_small_p_value_never_reads_as_zero(p: float, shown: str) -> None:
    # Regression: two decimals showed the clearest difference of E7's rerun as 'p 0.00'.
    row = {"paired": {"always_cheap": {"this_only": 16, "other_only": 0, "p": p}}}
    assert _against(row, "always_cheap") == f"+16 / -0, {shown}"


def test_the_results_page_shows_the_specialist_waiting_and_then_measured(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    publish(finished(tmp_path, "m17", "dry_run", {}).folder, docs)
    waiting = readme_block(docs)
    assert "| M17, a specialist adapter trained on the local model's verified answers " in waiting
    assert "it needs an NVIDIA GPU (H3)" in waiting
    metrics = {
        "base": "local/gemma-4-e4b",
        "adapter": "local/gemma-4-e4b+extract",
        "family": "extract_synth",
        "items": {"all": 300, "train": 210, "heldout": 90},
        "verified": 700,
        "shares": [
            {"model": "local/gemma-4-e4b", "acceptable": 0.8, "interval": [0.7, 0.87]},
            {"model": "local/gemma-4-e4b+extract", "acceptable": 0.9, "interval": [0.82, 0.95]},
        ],
        "differences": [
            {"items": 90, "difference": 0.1, "interval": [0.03, 0.17], "mcnemar_p": 0.01}
        ],
        "registered": {"done": True},
    }
    measured = tmp_path / "measured"
    publish(finished(tmp_path / "m", "m17", "measured", metrics).folder, measured)
    block = readme_block(measured)
    assert "700 of its answers passed the family's scorer" in block
    assert "| local/gemma-4-e4b+extract | 90.0% [82.0%, 95.0%] |" in block
    assert (
        "+10.0% [+3.0%, +17.0%] on 90 items, with a McNemar p of 0.01, and it was registered."
        in block
    )


def test_the_e7_table_says_which_arms_stopped_and_which_count_earlier_tasks(
    tmp_path: Path,
) -> None:
    def arm(name: str, tasks: int, **extra: Any) -> dict[str, Any]:
        rate = {"value": 1.0 if tasks else 0.0, "low": 0.0, "high": 1.0}
        return {
            "arm": name,
            "tasks": tasks,
            "passed": tasks,
            "success_rate": rate,
            "cost_usd": 0.2 * tasks,
            "cost_per_success_usd": 0.2 if tasks else None,
            "escalations": 0,
            "steps": {"mean": 9.0},
            "seconds": {"mean": 30.0},
            "lease": {},
            **extra,
        }

    kept = {"run_id": "20261215T083110Z", "commit": "60c0c4e", "tasks": 15}
    metrics = {
        "tasks": 40,
        "skipped": {},
        "arms": [
            arm("escalation", 40, kept=kept),
            arm("always_cheap", 40, kept={**kept, "tasks": 1}),
            arm("always_frontier", 22, stopped="the money ran out"),
            arm("balanced", 0, stopped="the money ran out"),
        ],
    }
    run = finished(tmp_path, "e7", "measured", metrics)
    docs = tmp_path / "docs"
    publish(run.folder, docs)
    block = readme_block(docs)
    assert "counts 15 tasks that run `20261215T083110Z` finished at commit `60c0c4e`" in block
    assert "The arm always_cheap counts 1 task that run" in block
    assert "The arm always_frontier stopped after 22 of its 40 tasks, because the money" in block
    # An arm that never ran has no success rate, which is not a rate of zero.
    assert "| balanced | 0 | not run |  |  |" in block
    assert "| balanced | 0 | not run |" in report_markdown(
        json.loads((run.folder / "summary.json").read_text())
    )
    chart = plots.e7_plot(metrics, tmp_path / "e7.png")
    assert chart.exists()


def test_the_readme_block_names_the_traced_config(tmp_path: Path) -> None:
    traced = [
        {**r, "config": "routed_traced", "p50_ms": r["p50_ms"] + 0.2}
        for r in e1_rows()
        if r["config"] == "pinned"
    ]
    metrics = {
        **aggregate(e1_rows() + traced),
        "tracing": {"sample_ratio": 1.0, "exports": 3, "bytes": 900},
    }
    docs = tmp_path / "docs"
    publish(finished(tmp_path, "e1", "measured", metrics).folder, docs)
    block = readme_block(docs)
    assert block.index("| pinned | 0.60 |") < block.index("| routed_traced | 0.80 |")
    assert "The 'routed_traced' row is 'routed' with every request traced" in block


def test_measured_agent_experiments_show_their_captured_replays_in_the_readme(
    tmp_path: Path,
) -> None:
    rate = {"value": 0.9, "low": 0.8, "high": 0.95}
    arm = {
        "arm": "economy",
        "sessions": 40,
        "steps": 70,
        "scored": 60,
        "agreed": 54,
        "agreement_rate": rate,
        "errors": 0,
        "cost_usd": 0.02,
        "cost_per_session_usd": 0.0005,
        "cost_per_agreement_usd": 0.00037,
        "escalations": 0,
        "cache_hit_rate": 0.1,
    }
    captured = {"app": "lha", "sessions": 40, "steps": 70, "scored": 60}
    e7 = {
        "arms": [],
        "tasks": 0,
        "skipped": {"always_local_medium": "no model is not an enabled model"},
        "captured": {**captured, "arms": [arm]},
    }
    variant = {"cost_per_session_usd": 0.0005, "cache_hit_rate": 0.1, "agreement_rate": rate}
    e6 = {
        "tasks": 0,
        "captured": {
            **captured,
            "variants": [{"variant": "no_cache_hints", **variant}],
            "compaction_agreement_change": 0.0,
        },
    }
    docs = tmp_path / "docs"
    for experiment, metrics in (("e6", e6), ("e7", e7)):
        publish(finished(tmp_path, experiment, "measured", metrics).folder, docs)
    block = readme_block(docs)
    assert "**E7, whether routing helps agents.** Measured in run" in block
    assert "It replayed 40 sessions that the app 'lha' ran" in block
    assert "| economy | 90.0% [80.0%, 95.0%] | 0.0005 | 0.0004 | 0 |" in block
    assert "The arm always_local_medium was skipped" in block
    assert "| no_cache_hints | 0.00050 | 10.0% | 90.0% [80.0%, 95.0%] |" in block
    assert "not measured yet" not in block
    for key, metrics in (("e6", e6), ("e7", e7)):
        report = report_markdown(
            {
                "experiment": key,
                "run_id": "r",
                "status": "measured",
                "hardware": "h",
                "metrics": metrics,
            }
        )
        assert "90.0% [80.0%, 95.0%]" in report


def test_reports_and_plots_for_every_experiment(tmp_path: Path) -> None:
    e2 = {
        "workloads": {
            "chat": [
                {
                    "rate": 2.0,
                    "ttft_p50_ms": 10.0,
                    "tpot_p50_ms": 1.0,
                    "output_tokens_per_s": 100.0,
                    "goodput_share": 1.0,
                    "goodput_per_s": 2.0,
                }
            ]
        }
    }
    e3 = {
        "reference": "ref",
        "shares": [
            {"suite": "s", "model": "q4", "n": 10, "acceptable": 0.6, "interval": [0.3, 0.8]},
            {"suite": "s", "model": "ref", "n": 10, "acceptable": 0.9, "interval": [0.6, 1.0]},
        ],
        "differences": [
            {
                "suite": "s",
                "variant": "q4",
                "items": 10,
                "difference": -0.3,
                "interval": [-0.6, -0.1],
                "mcnemar_p": 0.25,
            }
        ],
        "per_gpu_second": [
            {
                "suite": "s",
                "model": "q4",
                "acceptable_per_gpu_second": 1.5,
                "acceptable_per_usd": 4500.0,
            }
        ],
    }
    e4 = {
        "methods": {
            "none": [
                {"concurrency": 1, "tpot_p50_ms": 2.0, "speedup": 1.0, "acceptance_rate": None}
            ],
            "ngram": [
                {"concurrency": 1, "tpot_p50_ms": 1.0, "speedup": 2.0, "acceptance_rate": 0.6}
            ],
        }
    }
    e9 = {
        "workloads": {
            "chat": {
                "hosted_usd_per_request": 0.0005,
                "break_even_utilization": 0.33,
                "monthly_requests": 1.0,
                "curve": [{"utilization": 0.5, "local_usd": 0.001, "hosted_usd": 0.0005}],
            },
            "agent": None,
        }
    }
    for key, metrics in (("e2", e2), ("e3", e3), ("e4", e4), ("e9", e9)):
        text = report_markdown(
            {
                "experiment": key,
                "run_id": "r",
                "status": "dry_run",
                "hardware": "h",
                "metrics": metrics,
                "notes": ["a note"],
            }
        )
        assert text.count("\n|") >= 2
        assert "- a note" in text
        publish(finished(tmp_path, key, "measured", metrics).folder, tmp_path / "docs")
    # Regression: once measured, these experiments left the table of what waits and appeared
    # nowhere else on the results page.
    page = readme_block(tmp_path / "docs")
    assert "not measured yet" not in page
    for title in ("E2, local", "E3, the quality", "E4, speculative", "E9, self-hosting"):
        assert f"**{title}" in page
    # The reference comes first and is compared with nothing.
    ref = page.index("| s | ref | 10 | 90.0% [60.0%, 100.0%] | - | - |  |  |")
    q4 = "| s | q4 | 10 | 60.0% [30.0%, 80.0%] | -30.0% [-60.0%, -10.0%] | 0.250 | 1.50 | 4500 |"
    assert ref < page.index(q4)
    assert "| agent | - | no rate that E2 sent met the latency targets | - |" in page
    assert plots.e2_plots(e2, tmp_path)[0].exists()
    assert plots.e3_plot(e3, tmp_path / "e3.png").exists()
    assert plots.e4_plot(e4, tmp_path / "e4.png").exists()
    assert plots.e9_plot({**e9["workloads"]["chat"]}, tmp_path / "e9.png").exists()
    assert plots.color_for("pinned") == "#0072B2"
    assert plots.color_for("some-model") == plots.color_for("some-model")


def test_no_two_arms_of_e7s_plot_look_the_same(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: a color comes from a hash of the arm's name, so Terra, Sonnet and Fable were
    all drawn as one yellow dot, which the plot's legend could not tell apart."""
    rate = {"value": 0.9, "low": 0.8, "high": 1.0}
    names = ("always_frontier", "openai/gpt-6.1-terra", "anthropic/claude-sonnet-5-5", "cascade")
    assert len({plots.color_for(name) for name in names}) < len(names)
    drawn: list[Any] = []
    monkeypatch.setattr(plots.plt, "close", drawn.append)
    arms = [
        {"arm": name, "tasks": 40, "success_rate": rate, "cost_per_success_usd": 0.1}
        for name in names
    ]
    plots.e7_plot({"arms": arms}, tmp_path / "e7.png")
    monkeypatch.undo()
    [figure] = drawn
    points = [bar.lines[0] for bar in figure.axes[0].containers]
    plots.plt.close(figure)
    assert len({(p.get_color(), p.get_marker()) for p in points}) == len(names)


def test_published_copies_name_no_local_path(tmp_path: Path) -> None:
    """Regression: the first published manifests carried the full path of the checkout,
    which named the user whose machine ran them."""
    run = finished(tmp_path, "e1", "measured", aggregate(e1_rows()))
    manifest = run.folder / "manifest.json"
    checkout = Path.cwd().resolve()
    text = manifest.read_text().replace(
        '"command": "', f'"command": "{checkout}/.venv/bin/switchyard ', 1
    )
    manifest.write_text(text.replace('"cpu"', f'"home": "{Path.home()}/x", "cpu"', 1))
    publish(run.folder, tmp_path / "docs")
    published = (tmp_path / "docs" / "e1" / "manifest.json").read_text()
    assert str(checkout) not in published
    assert str(Path.home()) not in published
    assert '"command": ".venv/bin/switchyard ' in published
    assert without_local_paths("/a/b/c and /a/b", root=Path("/a/b"), home=Path("/h")) == "c and ."


def test_published_copies_name_the_commit_by_its_short_form(tmp_path: Path) -> None:
    """Regression: the scanner in `make check` flags a hex string whose Shannon entropy is above
    3.0 bits, which a 40-digit hash and even a 12-digit prefix reach, while 7 digits cannot,
    since 7 symbols carry at most log2(7), about 2.81 bits."""
    full = "5cf8e31a3b1fb91d0e4f57e0dbecaed29e41825d"  # pragma: allowlist secret
    run = Run("e1", root=tmp_path / "results", run_id="r", git={"sha": full, "dirty": False})
    run.finish("measured", aggregate(e1_rows()), environment_=ENV)  # type: ignore[arg-type]
    publish(run.folder, tmp_path / "docs")
    summary = json.loads((tmp_path / "docs" / "e1" / "summary.json").read_text())
    manifest = json.loads((tmp_path / "docs" / "e1" / "manifest.json").read_text())
    assert summary["git_sha"] == manifest["git"]["sha"] == full[:7]
    assert entropy(full[:12]) > 3.0 >= entropy(full[:7])


def entropy(text: str) -> float:
    counts = [text.count(c) for c in set(text)]
    return -sum(n / len(text) * math.log2(n / len(text)) for n in counts)


def test_a_temporary_folder_is_not_published() -> None:
    # Regression: E6 and E7 were published with a scratch folder in their command
    # line, whose name on macOS spells out the home folder of whoever ran them.
    text = (
        '["--config", "/private/tmp/claude-501/-Users-me--x/scratch/config.yaml"] '
        "/var/folders/ab/cd/T/run.db /tmp/y http://127.0.0.1:8088/v1"
    )
    found = without_local_paths(text, root=Path("/work/repo"), home=Path("/Users/me"))
    assert found == '["--config", "<tmp>"] <tmp> <tmp> http://127.0.0.1:8088/v1'
    assert "me" not in found
