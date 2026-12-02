"""The state gauges and the event counters of design section 13.2, read from the gateway's registry."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from support.gateway import gateway_harness
from switchyard.execution import observe
from switchyard.governance.approvals import Subject

LARGE = {
    "model": "fake/large",
    "messages": [{"role": "user", "content": "Summarize the report."}],
    "max_tokens": 50,
}


def sample(h: Any, name: str, **labels: str) -> float | None:
    return h.gateway.metrics.registry.get_sample_value(name, labels)


async def test_state_gauges_follow_budgets_lambda_approvals_and_backends(tmp_path: Path) -> None:
    overrides = {
        "budgets": [
            {
                "id": "daily",
                "scope": "app:default",
                "period": "day",
                "limit_usd": 1.0,
                "count_local": True,
                "count_synthetic": True,
            }
        ],
        "apps": {"default": {"loop_guard": False, "cache": {"exact": False, "semantic": False}}},
    }
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        spent = await h.client.post("/v1/chat/completions", json=LARGE)
        assert spent.status_code == 200
        h.gateway.governance.approvals.create(
            "large-model", Subject(kind="request", app="default", key_id="k", model="fake/large")
        )
        observe.refresh(h.gateway)
        assert sample(h, "switchyard_approvals_pending") == 1.0
        ratio = sample(h, "switchyard_budget_spend_ratio", budget="daily")
        assert ratio is not None
        assert 0.0 < ratio < 1.0
        pace = sample(h, "switchyard_budget_pace_ratio", budget="daily")
        assert pace is not None
        assert 0.0 <= pace <= 1.0
        assert sample(h, "switchyard_lambda", app="default") == h.gateway.governance.lambda_for(
            "default"
        )
        assert sample(h, "switchyard_backend_queue_depth", backend="fake-local") == 0.0
        assert sample(h, "switchyard_backend_kv_cache_usage", backend="fake-local") is not None
        awake = sample(h, "switchyard_backend_residency", backend="fake-local", model="fake/small")
        assert awake == observe.AWAKE
        # The API backend is not local, so it has no queue or residency of ours to report.
        assert sample(h, "switchyard_backend_queue_depth", backend="fake-api") is None
        # This machine's GPUs, if any, are read through NVML, and none means no series at all.
        power = observe.gpu_power()
        assert all(
            sample(h, "switchyard_gpu_power_watts", gpu=str(i)) == w for i, w in power.items()
        )


async def test_a_lease_budget_has_no_spend_ratio_series(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, overrides={"apps": {"default": {}}}) as h:
        lease = await h.client.post("/v1/leases", json={"max_usd": 1.0, "ttl_s": 600})
        assert lease.status_code in (200, 201), lease.text
        observe.refresh(h.gateway)
        names = {
            s.labels.get("budget")
            for m in h.gateway.metrics.registry.collect()
            if m.name == "switchyard_budget_spend_ratio"
            for s in m.samples
        }
        assert not any(str(n).startswith("lease:") for n in names)


async def test_fitting_counts_the_transforms_it_applies(tmp_path: Path) -> None:
    huge = "rows " * 60_000
    messages = [
        {"role": "user", "content": "Audit these query results."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "query", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": huge},
        {"role": "user", "content": "And the next step?"},
        {"role": "assistant", "content": "Working on it."},
        {"role": "user", "content": "Summarize."},
    ]
    tools = [{"type": "function", "function": {"name": "query", "parameters": {"type": "object"}}}]
    overrides = {
        "apps": {"default": {"allow_context_transform": True, "allowed_models": ["fake/small"]}}
    }
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        r = await h.client.post(
            "/v1/chat/completions",
            json={
                "model": "switchyard/auto",
                "messages": messages,
                "tools": tools,
                "switchyard": {"include_trace": True},
            },
        )
        assert r.status_code == 200, r.text
        decided = sum(
            s.value
            for m in h.gateway.metrics.registry.collect()
            if m.name == "switchyard_decisions"
            for s in m.samples
            if s.name == "switchyard_decisions_total" and s.labels["model"] == "fake/small"
        )
        assert decided >= 1
        kinds = {
            s.labels["kind"]: s.value
            for m in h.gateway.metrics.registry.collect()
            if m.name == "switchyard_context_transforms"
            for s in m.samples
            if s.name == "switchyard_context_transforms_total"
        }
        assert kinds.get("tool_result_trimmed", 0) >= 1
