"""The eval harness end to end on fakes, which are the acceptance checks of M6 that need a gateway."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from switchyard.cli.eval_cmds import in_process, prepare_smoke, run_smoke, smoke_config
from switchyard.core.config_load import deep_merge, parse_config
from switchyard.cost.catalog import load_catalog
from switchyard.evals.reports import load_cells, write_report
from switchyard.evals.runner import PreflightRefused, Runner, RunSettings
from switchyard.execution.gateway import Gateway

FLAGS = {"SWITCHYARD_ALLOW_PAID": "1", "SWITCHYARD_DEV_BUDGET_USD": "1.00"}


async def test_smoke_intervals_contain_the_planted_skills(tmp_path: Path) -> None:
    settings, config, catalog = prepare_smoke(tmp_path)
    result = await run_smoke(settings, config, catalog)
    assert len(result.cells) == 120
    assert not any("error" in c for c in result.cells)
    groups, comparisons = write_report(tmp_path, config)
    assert len(groups) == 10
    assert all(g.contains_planted for g in groups)
    assert comparisons[0].n == 60
    for name in ("matrix.parquet", "run.json", "report.md", "report.html", "report.png"):
        assert (tmp_path / name).exists(), name
    run = json.loads((tmp_path / "run.json").read_text())
    assert run["cells"] == 120
    assert run["refusals"] == 0
    assert run["versions"]["switchyard"]


async def test_runs_resume_and_reuse_cached_answers(tmp_path: Path) -> None:
    settings, config, catalog = prepare_smoke(tmp_path)
    first = await run_smoke(settings, config, catalog)
    lines = (tmp_path / "cells.jsonl").read_text().splitlines()
    second = await run_smoke(settings, config, catalog)
    # Every cell was finished, so the second run calls nothing and adds no lines.
    assert (tmp_path / "cells.jsonl").read_text().splitlines() == lines
    assert [c["acceptable"] for c in second.cells] == [c["acceptable"] for c in first.cells]
    (tmp_path / "cells.jsonl").write_text("\n".join(lines[:30]) + "\n")
    third = await run_smoke(settings, config, catalog)
    assert len(third.cells) == 120
    assert sum(1 for c in load_cells(tmp_path) if c["cached"]) >= 90


def paid_config(tmp_path: Path) -> Any:
    """The smoke config with fake/large served by a fake that the spend guard must treat as paid."""
    raw = smoke_config(tmp_path).model_dump(mode="json", by_alias=True, exclude_none=True)
    raw["providers"][1]["simulate_paid"] = True
    return parse_config(deep_merge(raw, {}), env={})


async def run_paid(tmp_path: Path, env: dict[str, str], **kw: Any) -> Any:
    config = paid_config(tmp_path)
    catalog = load_catalog(config.catalog)
    settings = RunSettings(
        suites=["smoke"],
        models=["fake/small", "fake/large"],
        out_dir=tmp_path / "out",
        cache_path=tmp_path / "cache.sqlite",
        spend_path=tmp_path / "dev_spend.json",
        **kw,
    )
    async with in_process(config, catalog, env) as client:
        return await Runner(settings, config, catalog, client, env).run()


async def test_paid_calls_are_refused_without_both_flags(tmp_path: Path) -> None:
    with pytest.raises(PreflightRefused, match="SWITCHYARD_ALLOW_PAID"):
        await run_paid(tmp_path, {})
    result = await run_paid(tmp_path, {}, yes=True)
    paid = [c for c in result.cells if c["model"] == "fake/large"]
    free = [c for c in result.cells if c["model"] == "fake/small"]
    assert len(paid) == 60
    assert all(str(c["skipped"]).startswith("spend refused: paid calls need") for c in paid)
    assert all(c.get("acceptable") is not None for c in free)
    assert result.spent_usd == 0.0
    assert not (tmp_path / "dev_spend.json").exists()


async def test_paid_calls_stop_at_the_cap(tmp_path: Path) -> None:
    with pytest.raises(PreflightRefused, match="may spend"):
        await run_paid(tmp_path, FLAGS, max_usd=0.005)
    result = await run_paid(tmp_path, FLAGS, max_usd=0.005, yes=True, concurrency=4)
    paid = [c for c in result.cells if c["model"] == "fake/large"]
    answered = [c for c in paid if not c.get("skipped")]
    refused = [c for c in paid if str(c.get("skipped", "")).startswith("spend refused")]
    assert answered
    assert refused
    assert len(answered) + len(refused) == 60
    assert 0 < result.spent_usd <= 0.005
    spend = json.loads((tmp_path / "dev_spend.json").read_text())
    assert spend["spent_nusd"] == round(result.spent_usd * 1e9)
    within = await run_paid(tmp_path / "again", FLAGS, max_usd=1.0)
    assert within.refusals == 0


async def test_a_resumed_run_asks_again_what_the_spend_guard_refused(tmp_path: Path) -> None:
    # Regression: a refused cell was saved without an error, so a run resumed with a larger cap
    # took it for finished and never asked the paid model.
    first = await run_paid(tmp_path, FLAGS, max_usd=0.005, yes=True, concurrency=4)
    assert [c for c in first.cells if str(c.get("skipped", "")).startswith("spend refused")]
    resumed = await run_paid(tmp_path, FLAGS, max_usd=1.0, yes=True)
    paid = [c for c in resumed.cells if c["model"] == "fake/large"]
    assert len(paid) == 60
    assert not [c for c in paid if c.get("skipped")]
    assert resumed.refusals == 0


async def test_the_gateway_builds_no_adapter_for_a_paid_provider_without_both_flags(
    tmp_path: Path,
) -> None:
    config = paid_config(tmp_path)
    catalog = load_catalog(config.catalog)
    blocked = Gateway(config, catalog, env={})
    assert blocked.disabled_providers == {"fake-api": "SWITCHYARD_ALLOW_PAID is not 1"}
    assert "fake-api" not in blocked.adapters
    allowed = Gateway(config, catalog, env=FLAGS)
    assert allowed.disabled_providers == {}
    assert "fake-api" in allowed.adapters
    async with in_process(config, catalog, {}) as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={"model": "fake/large", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 404
