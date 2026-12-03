"""E6 and E7 over AgentLoop, as dry runs on fakes, and the switch for cache plans (M16)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from support.gateway import FAST_PROFILE, fake_config, gateway_harness
from switchyard.agentloop.tasks import load_tasks
from switchyard.bench.agents import E6_VARIANTS, e7_arms, run_e6, run_e7
from switchyard.cost.catalog import load_catalog
from switchyard.execution.gateway import Wiring
from switchyard.providers.fake.engine import FakeEngine
from switchyard.providers.fake.profile import load_profile
from switchyard.providers.fake.server import create_fake_app

CASCADE = {
    "agent-cascade": {
        "type": "cascade",
        "steps": [
            {"model": "fake/small", "verifiers": ["schema"], "threshold": 0.8},
            {"model": "fake/large"},
        ],
    }
}


class Recording(httpx.ASGITransport):
    def __init__(self, app: Any) -> None:
        super().__init__(app=app)
        self.bodies: list[dict[str, Any]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.content:
            self.bodies.append(json.loads(request.content))
        return await super().handle_async_request(request)


async def test_turning_cache_plans_off_sends_no_cache_key(tmp_path: Path) -> None:
    for plans in (True, False):
        transport = Recording(create_fake_app(FakeEngine(load_profile(FAST_PROFILE))))
        overrides = {
            "providers": [
                {
                    "id": "fake-local",
                    "kind": "openai_compat",
                    "profile": "openai",
                    "base_url": "http://fake.test/v1",
                    "local": True,
                },
                {"id": "fake-api", "kind": "fake", "profile_file": str(FAST_PROFILE)},
            ],
            "apps": {"default": {"cache_plans": plans}},
        }
        wiring = Wiring(transports={"fake-local": transport})
        async with gateway_harness(tmp_path / str(plans), overrides=overrides, wiring=wiring) as h:
            body = {"model": "fake/small", "messages": [{"role": "user", "content": "hi"}]}
            assert (await h.client.post("/v1/chat/completions", json=body)).status_code == 200
        assert ("prompt_cache_key" in transport.bodies[0]) is plans


def test_e7_runs_only_the_arms_this_config_has() -> None:
    config = fake_config(Path("unused"), overrides={"policies": CASCADE})
    arms, skipped = e7_arms(
        config, frontier="fake/large", local_medium=None, cascade="agent-cascade"
    )
    assert set(arms) == {"always_frontier", "balanced", "cascade"}
    assert "always_local_medium" in skipped
    _, skipped = e7_arms(
        config, frontier="fake/large", local_medium="fake/small", cascade="balanced"
    )
    assert "not a cascade policy" in skipped["cascade"]


async def test_e7_reports_each_arm_with_its_lease_as_a_dry_run(tmp_path: Path) -> None:
    config = fake_config(tmp_path, overrides={"policies": CASCADE})
    tasks = [t for t in load_tasks() if t.level == 1]
    summary = await run_e7(
        config,
        load_catalog(config.catalog),
        tasks,
        root=tmp_path / "results",
        frontier="fake/large",
        local_medium="fake/small",
        cascade="agent-cascade",
    )
    assert summary["status"] == "dry_run"
    arms = {row["arm"]: row for row in summary["metrics"]["arms"]}
    assert set(arms) == {"always_frontier", "always_local_medium", "balanced", "cascade"}
    for row in arms.values():
        assert row["tasks"] == 10
        assert row["lease"]["requests"] > 0
    folder = tmp_path / "results" / "e7" / summary["run_id"]
    assert (folder / "success_vs_cost.png").exists()
    assert (folder / "report.md").exists()


async def test_e6_replays_the_sessions_under_every_caching_variant(tmp_path: Path) -> None:
    config = fake_config(tmp_path)
    tasks = [t for t in load_tasks() if t.level == 2][:4]
    summary = await run_e6(config, load_catalog(config.catalog), tasks, root=tmp_path / "results")
    assert summary["status"] == "dry_run"
    names = [row["variant"] for row in summary["metrics"]["variants"]]
    assert names == ["no_cache_hints", *E6_VARIANTS]
    first, measured = summary["metrics"]["variants"][0], summary["metrics"]["variants"][1]
    assert first["cost_per_session_usd"] >= measured["cost_per_session_usd"]
    assert isinstance(summary["metrics"]["compaction_success_change"], float)
