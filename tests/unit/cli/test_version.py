from __future__ import annotations

from typer.testing import CliRunner

from switchyard.cli.main import _version_of, app


def test_version_prints_switchyard_and_python() -> None:
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert "switchyard" in result.output
    assert "python" in result.output
    assert "fastapi" in result.output


def test_version_of_missing_package() -> None:
    assert _version_of("no-such-package-anywhere") == "not installed"
