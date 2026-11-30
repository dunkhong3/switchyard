"""Costs on responses and the request lookup, end to end through the gateway (design sections 5.1 and 8)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from support.gateway import gateway_harness
from switchyard.core.types import Usage
from switchyard.cost.estimate import usage_cost
from switchyard.cost.money import format_usd

USER = [{"role": "user", "content": "Say hello"}]


def chat(model: str, **kw: Any) -> dict[str, Any]:
    return {"model": model, "messages": USER, **kw}


async def test_an_api_model_answer_carries_its_exact_cost(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        resp = await h.client.post("/v1/chat/completions", json=chat("fake/large"))
        assert resp.status_code == 200, resp.text
        rid = resp.headers["x-switchyard-request-id"]
        summary = (await h.client.get(f"/v1/requests/{rid}")).json()
        usage = Usage.model_validate(summary["usage"])
        entry = h.gateway.catalog.get("fake/large")
        assert entry is not None
        expected = format_usd(usage_cost(entry, usage).total_nusd)
        assert resp.headers["x-switchyard-cost-usd"] == expected
        assert summary["cost_usd"] == expected
        assert summary["cost_breakdown"]["estimated_usd"] is not None
        assert summary["attempts"][0]["cost_usd"] == expected
        assert summary["final_model"] == "fake/large"
        assert "key_id" not in summary
        metrics = (await h.client.get("/metrics")).text
        assert "switchyard_cost_usd_total" in metrics


async def test_a_local_model_costs_no_cash_but_records_gpu_time(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        resp = await h.client.post("/v1/chat/completions", json=chat("fake/small"))
        assert resp.headers["x-switchyard-cost-usd"] == "0.000000000"
        rid = resp.headers["x-switchyard-request-id"]
        summary = (await h.client.get(f"/v1/requests/{rid}")).json()
        assert summary["cost_breakdown"]["estimated_usd"] is None
        assert summary["attempts"][0]["gpu_seconds"] > 0


async def test_streams_read_their_cost_from_the_lookup(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        resp = await h.client.post("/v1/chat/completions", json=chat("fake/large", stream=True))
        assert resp.status_code == 200
        assert "x-switchyard-cost-usd" not in resp.headers
        rid = resp.headers["x-switchyard-request-id"]
        summary = (await h.client.get(f"/v1/requests/{rid}")).json()
        assert summary["stream"] is True
        assert summary["cost_usd"] not in (None, "0.000000000")


async def test_the_lookup_falls_back_to_the_ledger(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        resp = await h.client.post("/v1/chat/completions", json=chat("fake/large"))
        rid = resp.headers["x-switchyard-request-id"]
        recent = (await h.client.get(f"/v1/requests/{rid}")).json()
        await h.gateway.ledger.flush()
        h.gateway.recent.clear()
        stored = (await h.client.get(f"/v1/requests/{rid}")).json()
        for field in ("id", "status", "final_model", "cost_usd", "cost_breakdown", "stream"):
            assert stored[field] == recent[field], field
        assert stored["usage"]["input_tokens"] == recent["usage"]["input_tokens"]
        assert [a["cost_usd"] for a in stored["attempts"]] == [
            a["cost_usd"] for a in recent["attempts"]
        ]
        missing = await h.client.get("/v1/requests/does-not-exist")
        assert missing.status_code == 404


async def test_only_the_owning_key_or_an_admin_can_read_a_request(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, auth="keys") as h:
        assert h.keys is not None
        owner, _ = await h.keys.create("owner")
        other, _ = await h.keys.create("other")
        resp = await h.client.post(
            "/v1/chat/completions",
            json=chat("fake/small"),
            headers={"authorization": f"Bearer {owner}"},
        )
        rid = resp.headers["x-switchyard-request-id"]
        path = f"/v1/requests/{rid}"
        mine = await h.client.get(path, headers={"authorization": f"Bearer {owner}"})
        assert mine.status_code == 200
        theirs = await h.client.get(path, headers={"authorization": f"Bearer {other}"})
        assert theirs.status_code == 404
        assert (await h.client.get(path, headers=h.headers())).status_code == 200
        assert (await h.client.get(path)).status_code == 401
