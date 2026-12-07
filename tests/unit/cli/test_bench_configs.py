"""`switchyard bench gateway` takes only the configs E1 knows."""

from __future__ import annotations

from typer.testing import CliRunner

from switchyard.cli.main import app


def test_the_overhead_benchmark_refuses_an_unknown_config() -> None:
    result = CliRunner().invoke(app, ["bench", "gateway", "--configs", "routed,traced"])
    assert result.exit_code == 2
    assert "traced" in result.output
    assert "routed_traced" in result.output
