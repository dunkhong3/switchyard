"""`switchyard bench gateway` takes only the configs E1 knows, and `bench agents` reads thresholds."""

from __future__ import annotations

import pytest
import typer
from typer.testing import CliRunner

from switchyard.cli.bench_cmds import _thresholds
from switchyard.cli.main import app


def test_the_overhead_benchmark_refuses_an_unknown_config() -> None:
    result = CliRunner().invoke(app, ["bench", "gateway", "--configs", "routed,traced"])
    assert result.exit_code == 2
    assert "traced" in result.output
    assert "routed_traced" in result.output


def test_escalation_thresholds_are_read_as_name_value_pairs() -> None:
    assert _thresholds("") == {}
    assert _thresholds("tool_errors=3, steps_factor=1.5,retries=none") == {
        "tool_errors": 3,
        "steps_factor": 1.5,
        "retries": None,
    }
    with pytest.raises(typer.BadParameter):
        _thresholds("tool_errors")
