"""Cascades online with the fake models, which are the acceptance checks of M8 that need a gateway."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import select

from support.gateway import DEFAULT_PROFILE, gateway_harness
from switchyard.telemetry.ledger.schema import attempts, verifier_results

SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
CASCADE = {
    "type": "cascade",
    "steps": [
        {"model": "fake/small", "verifiers": ["schema", "logprob"], "threshold": 0.8},
        {"model": "fake/large"},
    ],
}


def broken_json_profile(tmp_path: Path) -> Path:
    """The default fakes, sped up, with fake/small always cutting its JSON short."""
    raw: dict[str, Any] = yaml.safe_load(DEFAULT_PROFILE.read_text())
    raw["models"]["fake/small"]["json_error_rate"] = 1.0
    raw["time_scale"] = 0.01
    path = tmp_path / "broken.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def overrides(app: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"policies": {"casc": CASCADE}, "apps": {"default": {"policy": "casc", **(app or {})}}}


def body(**kw: Any) -> dict[str, Any]:
    return {
        "model": "switchyard/auto",
        "messages": [{"role": "user", "content": "Give the name Ada as JSON."}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "n", "schema": SCHEMA, "strict": True},
        },
        **kw,
    }


async def table(h: Any, t: Any) -> list[dict[str, Any]]:
    await h.gateway.ledger.flush()
    async with h.gateway.db.connect() as conn:
        return [dict(r) for r in (await conn.execute(select(t))).mappings().all()]


async def test_a_schema_failure_escalates(tmp_path: Path) -> None:
    async with gateway_harness(
        tmp_path, overrides=overrides(), profile=broken_json_profile(tmp_path)
    ) as h:
        resp = await h.client.post("/v1/chat/completions", json=body())
        assert resp.status_code == 200, resp.text
        assert resp.headers["x-switchyard-cascade-steps"] == "2"
        assert resp.headers["x-switchyard-model"] == "fake/large"
        assert "x-switchyard-degraded" not in resp.headers
        rows = await table(h, verifier_results)
        schema_rows = [r for r in rows if r["verifier"] == "schema"]
        assert any(r["step"] == 0 and r["passed"] == 0 for r in schema_rows)
        assert sorted({a["step"] for a in await table(h, attempts)}) == [0, 1]
        escalations = [
            s
            for m in h.gateway.metrics.registry.collect()
            if m.name == "switchyard_cascade_escalations"
            for s in m.samples
            if s.name == "switchyard_cascade_escalations_total"
        ]
        assert [(s.labels["from_model"], s.value) for s in escalations] == [("fake/small", 1.0)]


async def test_a_budget_cut_returns_the_best_answer_so_far(tmp_path: Path) -> None:
    # The cap admits fake/large's expected cost but not its worst case, so the
    # escalation cannot reserve and the cheap step's answer is returned.
    async with gateway_harness(
        tmp_path, overrides=overrides(), profile=broken_json_profile(tmp_path)
    ) as h:
        resp = await h.client.post(
            "/v1/chat/completions", json=body(switchyard={"max_cost_usd": 0.01})
        )
        assert resp.status_code == 200, resp.text
        assert resp.headers["x-switchyard-degraded"] == "budget_cascade_cut"
        assert resp.headers["x-switchyard-model"] == "fake/small"
        assert resp.headers["x-switchyard-cascade-steps"] == "1"


async def test_streams_skip_cascades_by_default(tmp_path: Path) -> None:
    async with gateway_harness(
        tmp_path, overrides=overrides(), profile=broken_json_profile(tmp_path)
    ) as h:
        resp = await h.client.post("/v1/chat/completions", json=body(stream=True))
        assert resp.status_code == 200
        assert "x-switchyard-cascade-steps" not in resp.headers
        assert resp.headers["x-switchyard-model"] == "fake/large"
        assert {a["step"] for a in await table(h, attempts)} == {0}
        assert await table(h, verifier_results) == []


async def test_buffer_mode_runs_the_cascade_and_replays_it_as_sse(tmp_path: Path) -> None:
    app = {"cascade_streaming": "buffer"}
    async with gateway_harness(
        tmp_path, overrides=overrides(app), profile=broken_json_profile(tmp_path)
    ) as h:
        resp = await h.client.post("/v1/chat/completions", json=body(stream=True))
        assert resp.status_code == 200
        chunks = [
            json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: {")
        ]
        text = "".join(
            c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices")
        )
        assert json.loads(text)["name"]
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        assert resp.headers["x-switchyard-model"] == "fake/large"
        assert sorted({a["step"] for a in await table(h, attempts)}) == [0, 1]
