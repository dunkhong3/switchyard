"""The benchmark pipelines end to end with tiny settings (acceptance checks of M11).

E1 runs for real against processes on this machine, and E2, E3, E4 and E9
run as dry runs against the fake server, which must finish and say they
measured nothing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from switchyard.bench import breakeven, gateway_bench, quantization, serving
from switchyard.cli.main import app


async def test_e1_measures_the_gateway_against_direct_calls(tmp_path: Path) -> None:
    settings = gateway_bench.E1Settings(
        concurrency=(2,),
        duration_s=0.6,
        repeats=1,
        embedding_texts=0,
        flamegraph=False,
        root=tmp_path,
    )
    summary = await gateway_bench.run_e1(settings)
    assert summary["status"] == "measured"
    points = {(p["config"], p["concurrency"]): p for p in summary["metrics"]["points"]}
    assert set(points) == {(c, 2) for c in gateway_bench.CONFIGS}
    routed = points[("routed", 2)]
    assert routed["added_p50_ms"] is not None
    assert routed["cpu_ms_per_request"]["median"] > 0
    assert {"guard", "route", "record"} <= set(routed["stages_ms"])
    traced = points[("routed_traced", 2)]
    assert traced["added_p50_ms"] is not None
    assert summary["metrics"]["tracing"]["exports"] > 0
    assert any("routed_traced config is routed" in note for note in summary["notes"])
    folder = tmp_path / "e1" / summary["run_id"]
    assert (folder / "overhead.png").exists()
    assert "| routed | 2 |" in (folder / "report.md").read_text()
    assert summary["metrics"]["embedding"] is None
    assert any("share this machine" in note for note in summary["notes"])


async def test_the_gpu_pipelines_pass_a_dry_run_and_say_so(tmp_path: Path) -> None:
    e2 = await serving.run_e2(
        serving.ServingSettings.dry(
            workloads=("chat", "agent"), rates=(4.0,), duration_s=1.0, root=tmp_path
        )
    )
    assert e2["status"] == "dry_run"
    chat = e2["metrics"]["workloads"]["chat"][0]
    assert chat["output_tokens_per_s"] > 0
    assert chat["goodput_share"] > 0.9
    assert any("measures nothing" in n for n in e2["notes"])
    e4 = await serving.run_e4(
        serving.SpeculativeSettings.dry(concurrency=(1,), duration_s=0.5, root=tmp_path)
    )
    assert e4["status"] == "dry_run"
    assert e4["metrics"]["methods"]["none"][0]["speedup"] == 1.0
    e3 = await quantization.run_e3(quantization.QuantizationSettings.dry(root=tmp_path))
    assert e3["status"] == "dry_run"
    assert e3["metrics"]["differences"][0]["variant"] == "fake/small"
    e2_summary = tmp_path / "e2" / e2["run_id"] / "summary.json"
    e9 = breakeven.run_e9(
        breakeven.BreakEvenSettings(str(e2_summary), 1.2, breakeven.Hosted(0.05, 0.2), "hosted/x"),
        tmp_path,
    )
    assert e9["status"] == "dry_run"
    assert e9["metrics"]["workloads"]["chat"]["break_even_utilization"] > 0


def saved(root: Path) -> tuple[int, str]:
    """How many raw rows the only run under a folder kept, and the status in its manifest."""
    (raw,) = root.glob("e*/*/raw.jsonl")
    manifest = json.loads((raw.parent / "manifest.json").read_text())
    return len(raw.read_text().splitlines()), manifest["status"]


@pytest.mark.parametrize("load", ["open_loop", "closed_loop"])
async def test_a_run_that_dies_keeps_the_points_it_measured(
    load: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: E2 and E4 wrote their rows after the last point, so hours of load on a rented
    # GPU were gone when a run died before it.
    real = getattr(serving, load)
    calls: list[None] = []

    async def dies(*args: Any, **kw: Any) -> Any:
        calls.append(None)
        if len(calls) == 2:
            raise RuntimeError("the machine went away")
        return await real(*args, **kw)

    monkeypatch.setattr(serving, load, dies)
    e2 = serving.ServingSettings.dry(workloads=("chat",), duration_s=1.0, root=tmp_path)
    e4 = serving.SpeculativeSettings.dry(duration_s=0.5, root=tmp_path)
    run = serving.run_e2(e2) if load == "open_loop" else serving.run_e4(e4)
    with pytest.raises(RuntimeError, match="the machine went away"):
        await run
    assert saved(tmp_path) == (1, "unfinished")


def test_the_check_fails_on_a_regression_and_the_readme_check_on_a_difference(
    tmp_path: Path,
) -> None:
    def summary(ms: float) -> dict[str, object]:
        point = {
            "config": "routed",
            "concurrency": 16,
            "added_p50_ms": {"median": ms, "min": ms, "max": ms},
        }
        return {"metrics": {"points": [point]}}

    def runs(name: str, *added: float) -> str:
        for turn, ms in enumerate(added):
            folder = tmp_path / name / "e1" / str(turn)
            folder.mkdir(parents=True)
            (folder / "summary.json").write_text(json.dumps(summary(ms)))
        return str(tmp_path / name)

    runner = CliRunner()
    # The medians of the turns are compared, so one slow turn is no regression.
    base = runs("base", 1.0, 1.0, 5.0)
    ok, bad = runs("ok", 1.15, 9.0, 1.1), runs("bad", 1.3, 1.3, 1.0)
    passed = runner.invoke(app, ["bench", "check", ok, base])
    assert passed.exit_code == 0
    assert "1.15 ms against 1.00, which is +15%, over 3 and 3 runs" in passed.output
    assert runner.invoke(app, ["bench", "check", bad, base]).exit_code == 1
    # A single summary works as well, and with nothing to compare the check does not pass.
    one = str(tmp_path / "ok" / "e1" / "0" / "summary.json")
    assert runner.invoke(app, ["bench", "check", one, base]).exit_code == 0
    assert runner.invoke(app, ["bench", "check", ok, str(tmp_path / "none")]).exit_code == 1
    # The docs check fails while a template's output is stale and passes once rendered.
    (tmp_path / "docs" / "results" / "e1").mkdir(parents=True)
    (tmp_path / "docs" / "results" / "e1" / "summary.json").write_text(
        json.dumps({"experiment": "e1", "status": "dry_run", "hardware": "a laptop"})
    )
    (tmp_path / "docs" / "templates").mkdir(parents=True)
    (tmp_path / "docs" / "templates" / "README.md").write_text("On {{e1.hardware}}.\n")
    root = ["--root", str(tmp_path)]
    assert runner.invoke(app, ["report", "docs", "--check", *root]).exit_code == 1
    assert runner.invoke(app, ["report", "docs", *root]).exit_code == 0
    assert runner.invoke(app, ["report", "readme", "--check", *root]).exit_code == 0
    assert (tmp_path / "README.md").read_text().endswith("On a laptop.\n")
