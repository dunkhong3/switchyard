"""The AgentLoop runner end to end on fake models (acceptance check of M16)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from typer.testing import CliRunner

from support.gateway import FAST_PROFILE, fake_config_dict, gateway_harness
from switchyard.agentloop.hard import hard_tasks
from switchyard.agentloop.runner import AgentLoop, unreached
from switchyard.agentloop.tasks import load_tasks
from switchyard.agentloop.variants import variants
from switchyard.cli.main import app as cli
from switchyard.core.clock import Deadline
from switchyard.core.errors import SpendRefused, UpstreamServerError
from switchyard.core.types import CanonicalResponse
from switchyard.cost.catalog import load_catalog
from switchyard.evals.spend import SpendGuard
from switchyard.providers.base import ProviderRequest
from switchyard.providers.fake.provider import FakeProvider

OPEN = {"loop_guard": False, "limits": {"rpm": None, "tpm": None, "concurrent": None}}
EVAL = {"apps": {"eval": {**OPEN, "cache": {"exact": False, "semantic": False}}}}


async def test_all_40_tasks_run_through_the_gateway_with_a_lease(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, overrides=EVAL) as h:
        config = h.gateway.config
        loop = AgentLoop(h.client, config, load_catalog(config.catalog), "fake/large", "run-1")
        report = await loop.run(load_tasks())
    metrics = report["metrics"]
    assert metrics["tasks"] == 40
    # fake/large takes each step right with a chance of 0.95, and most slips can be retried.
    assert metrics["passed"] >= 32
    assert metrics["success_rate"]["low"] <= metrics["success_rate"]["value"] <= 1.0
    assert set(metrics["by_level"]) == {"1", "2", "3", "4"}
    assert metrics["steps"]["mean"] > 1
    assert report["lease"]["requests"] == sum(r["steps"] for r in report["results"])
    first = report["results"][0]
    assert first["models"]
    assert set(first["models"]) == {"fake/large"}


async def test_generated_variants_run_through_the_gateway_on_the_fakes(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, overrides=EVAL) as h:
        config = h.gateway.config
        loop = AgentLoop(h.client, config, load_catalog(config.catalog), "fake/large", "run-v")
        report = await loop.run(variants(9, 2))
    metrics = report["metrics"]
    assert metrics["tasks"] == 9
    assert set(metrics["by_level"]) == {"5"}
    # Longer tasks give a fake more steps to slip on, so fewer pass than on the written ones.
    assert metrics["passed"] >= 7
    assert metrics["steps"]["mean"] >= 7


async def test_the_hard_tier_runs_through_the_gateway_on_the_fakes(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, overrides=EVAL) as h:
        config = h.gateway.config
        loop = AgentLoop(h.client, config, load_catalog(config.catalog), "fake/large", "run-h")
        report = await loop.run(hard_tasks(3, 1, 3))
    metrics = report["metrics"]
    assert metrics["tasks"] == 3
    assert set(metrics["by_level"]) == {"6"}
    # A hard task takes dozens of steps, each of which a fake may slip on and retry.
    assert metrics["steps"]["mean"] >= 20
    assert report["lease"]["requests"] == sum(r["steps"] for r in report["results"])


async def test_a_paid_model_needs_the_spend_flags_before_any_call(tmp_path: Path) -> None:
    overrides = {
        **EVAL,
        "providers": [
            {"id": "fake-local", "kind": "fake", "profile_file": str(FAST_PROFILE), "local": True},
            {
                "id": "fake-api",
                "kind": "fake",
                "profile_file": str(FAST_PROFILE),
                "simulate_paid": True,
            },
        ],
    }
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        config = h.gateway.config
        guard = SpendGuard({}, path=tmp_path / "spend.json")
        loop = AgentLoop(
            h.client, config, load_catalog(config.catalog), "fake/large", "run-2", guard=guard
        )
        with pytest.raises(SpendRefused, match="SWITCHYARD_ALLOW_PAID"):
            await loop.run(load_tasks()[:1])
        await h.gateway.ledger.flush()
        async with h.gateway.db.connect() as conn:
            from sqlalchemy import text

            assert (await conn.execute(text("SELECT COUNT(*) FROM requests"))).scalar() == 0


async def test_a_run_that_reaches_no_model_ends_without_failing_its_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: only E7 ended an arm at an outage, so `switchyard agentloop run` still wrote
    # down every task it had left as one that the model failed.
    tasks = [t for t in load_tasks() if t.level == 1][:5]
    answers = 0
    original = FakeProvider.complete

    async def until_the_network_goes(
        self: FakeProvider, req: ProviderRequest, deadline: Deadline
    ) -> CanonicalResponse:
        nonlocal answers
        if answers >= 8:
            raise UpstreamServerError("the network is unreachable", backend_id=self.id)
        answers += 1
        return await original(self, req, deadline)

    monkeypatch.setattr(FakeProvider, "complete", until_the_network_goes)
    async with gateway_harness(tmp_path, overrides=EVAL) as h:
        config = h.gateway.config
        loop = AgentLoop(h.client, config, load_catalog(config.catalog), "fake/large", "run-o")
        report = await loop.run(tasks)
    metrics = report["metrics"]
    assert 0 < metrics["tasks"] < len(tasks)
    assert metrics["stopped"].startswith("no model could be reached: 502 upstream_error")
    assert [r["stopped"] for r in report["results"]] == ["answer"] * metrics["tasks"]


@pytest.mark.parametrize(
    ("status", "details", "outage"),
    [
        (504, {}, True),
        (502, {}, True),
        (422, {"eliminated": {"fake/small": "unhealthy", "fake/large": "privacy"}}, True),
        (422, {"reasons": {"fake-api:fake/large": "rate_limited"}}, True),
        # These two say something about the request, so they stay the arm's own failure.
        (422, {"eliminated": {"fake/small": "context_overflow"}}, False),
        (400, {}, False),
    ],
)
def test_only_an_answer_that_no_model_gave_counts_as_an_outage(
    status: int, details: dict[str, Any], outage: bool
) -> None:
    body = {"error": {"message": "x", "code": "y"}, "switchyard": details}
    assert unreached(httpx.Response(status, json=body)) is outage


def test_the_command_runs_one_level_and_writes_its_report(tmp_path: Path) -> None:
    raw = fake_config_dict(tmp_path)
    raw["apps"]["eval"].update(OPEN)
    config = tmp_path / "switchyard.yaml"
    config.write_text(yaml.safe_dump(raw))
    out = tmp_path / "agentloop"
    result = CliRunner().invoke(
        cli,
        [
            "agentloop",
            "run",
            "--tasks",
            "l1",
            "--model",
            "fake/large",
            "--out",
            str(out),
            "--config",
            str(config),
        ],
    )
    assert result.exit_code == 0, result.output
    printed = json.loads(result.output)
    assert printed["tasks"] == 10
    report = json.loads(Path(printed["report"]).read_text())
    assert len(report["results"]) == 10
