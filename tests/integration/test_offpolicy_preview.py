"""Off-policy estimates in the policy preview, on traffic logged with exploration (M15)."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import text

from support.gateway import gateway_harness
from switchyard.core.config import PolicyConfig
from switchyard.cost.catalog import load_catalog
from switchyard.execution.feedback import record
from switchyard.execution.preview import preview, target_terms

EXPLORING = {
    "explore": True,
    "quality_floor": 0.0,
    "loop_guard": False,
    "cache": {"exact": False, "semantic": False},
    "limits": {"rpm": None, "tpm": None, "concurrent": None},
    "exploration": {"epsilon": 0.05, "daily_budget_usd": 10.0},
}


async def test_preview_estimates_a_candidate_from_labelled_logged_traffic(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, overrides={"apps": {"default": EXPLORING}}) as h:
        for i in range(60):
            body = {
                "model": "switchyard/auto",
                "messages": [{"role": "user", "content": f"Summarize note {i}."}],
                "max_tokens": 10,
            }
            sent = await h.client.post("/v1/chat/completions", json=body)
            assert sent.status_code == 200, sent.text
            await record(
                h.gateway,
                request_id=sent.headers["x-switchyard-request-id"],
                source="user",
                label="accept" if i % 3 else "reject",
            )
        cheaper = PolicyConfig(type="economy").model_dump(by_alias=True, mode="json")
        version = h.gateway.governance.registry.register("balanced", cheaper, "human:test")
        config = h.gateway.config
    report = await preview(config, load_catalog(config.catalog), "balanced", version.version, 3600)
    found = report["offpolicy"]
    assert found is not None
    assert found["labelled"] == 60
    assert abs(found["live_mean_reward"] - 40 / 60) < 1e-9
    for name in ("ips", "snips", "dr"):
        assert found[name]["n"] == 60
        assert found[name]["low"] <= found[name]["value"] <= found[name]["high"]


def test_the_candidates_chances_follow_its_own_exploration() -> None:
    trace = {
        "candidates": [{"model": "a", "q": 0.9}, {"model": "b", "q": 0.6}, {"model": "c"}],
        "plan": {"model": "a"},
        "exploration": {"epsilon": 0.1, "pool": ["a", "b"], "greedy": "a"},
    }
    assert target_terms(trace, "a") == pytest.approx((0.95, 0.9, 0.95 * 0.9 + 0.05 * 0.6))
    assert target_terms(trace, "c") == pytest.approx((0.0, 0.0, 0.95 * 0.9 + 0.05 * 0.6))
    greedy_only = {**trace, "exploration": {"epsilon": 0.0}}
    assert target_terms(greedy_only, "b") == pytest.approx((0.0, 0.6, 0.9))


async def test_a_replay_logs_no_shadow_decisions(tmp_path: Path) -> None:
    # Regression: the preview's replays ran every shadow version, which logged a
    # shadow decision for each replayed request and so inflated the shadow gate.
    async with gateway_harness(tmp_path, overrides={"apps": {"default": EXPLORING}}) as h:
        registry = h.gateway.governance.registry
        shadow = PolicyConfig(type="quality").model_dump(by_alias=True, mode="json")
        version = registry.register("balanced", shadow, "human:test")
        registry.shadow("balanced", version.version, "human:test")
        h.gateway.governance.refresh()
        for i in range(10):
            body = {
                "model": "switchyard/auto",
                "messages": [{"role": "user", "content": f"Summarize memo {i}."}],
            }
            assert (await h.client.post("/v1/chat/completions", json=body)).status_code == 200
        await h.gateway.ledger.flush()
        config = h.gateway.config

        async def shadows() -> int:
            async with h.gateway.db.connect() as conn:
                return int(
                    (await conn.execute(text("SELECT COUNT(*) FROM shadow_decisions"))).scalar()
                    or 0
                )

        before = await shadows()
        assert before == 10
        cheaper = PolicyConfig(type="economy").model_dump(by_alias=True, mode="json")
        candidate = registry.register("balanced", cheaper, "human:test")
        report = await preview(
            config, load_catalog(config.catalog), "balanced", candidate.version, 3600
        )
        assert report["requests"] == 10
        assert await shadows() == before
