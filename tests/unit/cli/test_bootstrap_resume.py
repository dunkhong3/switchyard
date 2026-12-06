"""A stopped router bootstrap resumes from its cached answers (design section 14.11)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner, Result

from switchyard.cli import router_cmds
from switchyard.cli.main import app as cli
from switchyard.cli.router_cmds import FINISHED, run_folder
from switchyard.cost.catalog import load_catalog
from switchyard.evals.inprocess import smoke_config
from switchyard.training.bootstrap import BootstrapSettings

NOW = datetime(2026, 12, 3, 10, 0, tzinfo=UTC)
ROOT = Path(__file__).resolve().parents[3]
CATALOG = load_catalog(ROOT / "catalog" / "models.yaml")


def test_a_stopped_run_is_resumed_and_a_finished_one_is_not(tmp_path: Path) -> None:
    # Regression: every run made a new stamped folder, so stopping a bootstrap threw
    # away every answer it had cached and the next run asked for them all again.
    assert run_folder(tmp_path, fresh=False, now=NOW) == tmp_path / "20261203T100000Z"
    stopped = tmp_path / "20261203T091802Z"
    stopped.mkdir()
    (tmp_path / "20261201T080000Z").mkdir()
    assert run_folder(tmp_path, fresh=False, now=NOW) == stopped
    assert run_folder(tmp_path, fresh=True, now=NOW) == tmp_path / "20261203T100000Z"
    (stopped / FINISHED).write_text("done\n")
    assert run_folder(tmp_path, fresh=False, now=NOW) == tmp_path / "20261203T100000Z"


def fake_bootstrap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[BootstrapSettings]:
    """Run the command on the smoke config with a bootstrap that only records its settings."""
    cfg = smoke_config(tmp_path / "cfg")
    evals = cfg.evals.model_copy(
        update={
            "results_dir": str(tmp_path / "results"),
            "response_cache": str(tmp_path / "cache" / "responses.sqlite"),
        }
    )
    cfg = cfg.model_copy(update={"evals": evals})
    seen: list[BootstrapSettings] = []

    async def record(settings: BootstrapSettings, *args: Any) -> SimpleNamespace:
        seen.append(settings)
        settings.out_dir.mkdir(parents=True, exist_ok=True)
        settings.results_dir.mkdir(parents=True, exist_ok=True)
        (settings.results_dir / "summary.md").write_text("# Router bootstrap\n")
        return SimpleNamespace(promoted=False, winner=None, version=None)

    @asynccontextmanager
    async def no_gateway(*args: Any) -> AsyncIterator[None]:
        yield None

    monkeypatch.setattr(router_cmds, "load_all", lambda config: (cfg, CATALOG))
    monkeypatch.setattr(router_cmds, "in_process", no_gateway)
    monkeypatch.setattr(router_cmds, "bootstrap", record)
    return seen


def bootstrap_cli(tmp_path: Path, *args: str) -> Result:
    return CliRunner().invoke(
        cli, ["router", "bootstrap", "--results", str(tmp_path / "published"), *args]
    )


def test_every_run_keeps_its_answers_in_the_shared_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: each run kept its cache in its own folder, so a run after a finished one
    # paid again for every answer the earlier run had already been given.
    seen = fake_bootstrap(tmp_path, monkeypatch)
    for _ in range(2):
        result = bootstrap_cli(tmp_path)
        assert result.exit_code == 0, result.output
    assert (seen[0].out_dir / FINISHED).exists()
    cache = tmp_path / "cache" / "responses.sqlite"
    assert [s.cache_path for s in seen] == [cache, cache]


def test_the_bootstrap_runs_only_the_models_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = fake_bootstrap(tmp_path, monkeypatch)
    assert bootstrap_cli(tmp_path).exit_code == 0
    assert bootstrap_cli(tmp_path, "--models", " fake/large ").exit_code == 0
    assert [s.models for s in seen] == [None, ["fake/large"]]
    unknown = bootstrap_cli(tmp_path, "--models", "fake/large,fake/huge")
    assert unknown.exit_code == 2
    assert "fake/huge" in unknown.output
    assert len(seen) == 2
