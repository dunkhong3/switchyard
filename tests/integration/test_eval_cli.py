from __future__ import annotations

from pathlib import Path

import yaml
from typer.testing import CliRunner

from switchyard.cli.eval_cmds import smoke_config
from switchyard.cli.main import app


def test_eval_commands_end_to_end(tmp_path: Path) -> None:
    runner = CliRunner()
    smoke = runner.invoke(app, ["eval", "smoke", "--out", str(tmp_path / "smoke")])
    assert smoke.exit_code == 0, smoke.output
    assert "every interval contains its planted skill" in smoke.output
    report = runner.invoke(app, ["eval", "report", str(tmp_path / "smoke")])
    assert report.exit_code == 0, report.output
    assert "| smoke | fake/large | chat |" in report.output
    config = smoke_config(tmp_path / "cfg").model_dump(
        mode="json", by_alias=True, exclude_none=True
    )
    path = tmp_path / "switchyard.yaml"
    path.write_text(yaml.safe_dump(config))
    out = tmp_path / "run"
    run = runner.invoke(
        app,
        [
            "eval",
            "run",
            "--suite",
            "smoke,nope",
            "--models",
            "fake/small",
            "--out",
            str(out),
            "--config",
            str(path),
        ],
    )
    assert run.exit_code == 0, run.output
    assert "60 cells" in run.output
    assert "Suite nope was skipped because no such suite." in (out / "report.md").read_text()


def test_synth_writes_the_same_family_every_time(tmp_path: Path) -> None:
    runner = CliRunner()
    first = runner.invoke(
        app,
        [
            "eval",
            "synth",
            "--family",
            "synth_reason",
            "--n",
            "25",
            "--seed",
            "3",
            "--out",
            str(tmp_path / "a.jsonl"),
        ],
    )
    again = runner.invoke(
        app,
        [
            "eval",
            "synth",
            "--family",
            "synth_reason",
            "--n",
            "25",
            "--seed",
            "3",
            "--out",
            str(tmp_path / "b.jsonl"),
        ],
    )
    assert first.exit_code == 0, first.output
    assert again.exit_code == 0, again.output
    assert "25 items" in first.output
    assert (tmp_path / "a.jsonl").read_text() == (tmp_path / "b.jsonl").read_text()
    bad = runner.invoke(app, ["eval", "synth", "--family", "nope"])
    assert bad.exit_code == 2


def test_router_promoted_lists_the_live_artifacts(tmp_path: Path) -> None:
    config = smoke_config(tmp_path / "cfg").model_dump(
        mode="json", by_alias=True, exclude_none=True
    )
    path = tmp_path / "switchyard.yaml"
    path.write_text(yaml.safe_dump(config))
    out = CliRunner().invoke(app, ["router", "promoted", "--config", str(path)])
    assert out.exit_code == 0, out.output
    assert out.output.strip() == "{}"
