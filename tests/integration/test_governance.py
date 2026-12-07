"""Budgets, approvals, leases, policy stages and the audit log through the gateway (acceptance checks of M12)."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import Any

from support.gateway import gateway_harness
from switchyard.governance.budgets import Budget

LARGE = {
    "model": "fake/large",
    "messages": [{"role": "user", "content": "Summarize the report."}],
    "max_tokens": 50,
}
OPEN = {"loop_guard": False, "limits": {"rpm": None, "tpm": None, "concurrent": None}}


def rules(**approvals: Any) -> dict[str, Any]:
    return {
        "approvals": {
            "rules": [{"name": "large-model", "when": {"model_glob": "fake/large"}}],
            **approvals,
        },
        "apps": {"default": dict(OPEN)},
    }


async def test_fail_fast_answers_with_an_approval_that_covers_only_the_same_request(
    tmp_path: Path,
) -> None:
    async with gateway_harness(tmp_path, overrides=rules()) as h:
        first = await h.client.post("/v1/chat/completions", json=LARGE)
        assert first.status_code == 403
        assert first.json()["error"]["code"] == "approval_required"
        approval_id = first.json()["switchyard"]["approval_id"]
        gov = h.gateway.governance
        gov.approvals.decide(approval_id, approve=True, decider="human:test")
        again = {**LARGE, "switchyard": {"approval_id": approval_id}}
        changed = {**again, "messages": [{"role": "user", "content": "Delete the report."}]}
        refused = await h.client.post("/v1/chat/completions", json=changed)
        assert refused.status_code == 403
        assert refused.json()["switchyard"]["reason"] == "the request changed since it was approved"
        larger = await h.client.post("/v1/chat/completions", json={**again, "max_tokens": 4000})
        assert larger.status_code == 403
        ok = await h.client.post("/v1/chat/completions", json=again)
        assert ok.status_code == 200
        assert gov.approvals.get(approval_id).state == "consumed"  # type: ignore[union-attr]
        reused = await h.client.post("/v1/chat/completions", json=again)
        assert reused.status_code == 403
        small = await h.client.post("/v1/chat/completions", json={**LARGE, "model": "fake/small"})
        assert small.status_code == 200
        assert [r["action"] for r in gov.audit.rows(10)][:1] == ["approval.approved"]


async def test_hold_waits_for_a_decision_and_refuses_when_none_comes(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, overrides=rules(default_mode="hold", hold_max_s=1)) as h:
        gov = h.gateway.governance

        async def approve_when_pending() -> None:
            for _ in range(200):
                pending = gov.approvals.list("pending")
                if pending:
                    gov.approvals.decide(pending[0].id, approve=True, decider="human:test")
                    return
                await asyncio.sleep(0.01)

        decider = asyncio.create_task(approve_when_pending())
        held = await h.client.post("/v1/chat/completions", json=LARGE)
        await decider
        assert held.status_code == 200
        timed_out = await h.client.post("/v1/chat/completions", json=LARGE)
        assert timed_out.status_code == 403
        assert gov.approvals.get(timed_out.json()["switchyard"]["approval_id"]).state == "pending"  # type: ignore[union-attr]


async def test_a_client_wait_turns_fail_fast_into_a_hold(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, overrides=rules()) as h:
        body = {**LARGE, "switchyard": {"approval_wait_s": 1}}
        started = asyncio.get_running_loop().time()
        waited = await h.client.post("/v1/chat/completions", json=body)
        assert waited.status_code == 403
        assert asyncio.get_running_loop().time() - started >= 0.9


async def test_degrade_routes_to_the_best_model_that_needs_no_approval(tmp_path: Path) -> None:
    overrides = rules()
    overrides["apps"]["default"]["approval_mode"] = "degrade"
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        body = {**LARGE, "model": "switchyard/auto", "switchyard": {"policy": "quality"}}
        resp = await h.client.post("/v1/chat/completions", json=body)
        assert resp.status_code == 200
        assert resp.headers["x-switchyard-model"] == "fake/small"
        assert resp.headers["x-switchyard-degraded"] == "approval_avoided"
        assert h.gateway.governance.approvals.list("pending") == []


async def test_an_expired_approval_no_longer_covers_its_request(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, overrides=rules(expiry_s=1)) as h:
        approval_id = (await h.client.post("/v1/chat/completions", json=LARGE)).json()[
            "switchyard"
        ]["approval_id"]
        h.gateway.governance.approvals.decide(approval_id, approve=True, decider="human:test")
        await asyncio.sleep(1.1)
        resp = await h.client.post(
            "/v1/chat/completions", json={**LARGE, "switchyard": {"approval_id": approval_id}}
        )
        assert resp.status_code == 403
        assert resp.json()["switchyard"]["reason"] == "it is expired"


async def test_a_lease_exhausts_and_summarizes_its_run(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, overrides={"apps": {"default": dict(OPEN)}}) as h:
        opened = await h.client.post(
            "/v1/leases",
            json={"max_usd": 0.004, "ttl_s": 600, "on_exhausted": "error", "purpose": "test run"},
        )
        assert opened.status_code == 200
        lease = opened.json()
        assert lease["state"] == "active"
        codes = []
        for i in range(10):
            body = {
                **LARGE,
                "messages": [{"role": "user", "content": f"step {i}"}],
                "switchyard": {"lease_id": lease["id"]},
            }
            resp = await h.client.post("/v1/chat/completions", json=body)
            codes.append(resp.status_code)
            if resp.status_code != 200:
                assert resp.json()["error"]["code"] in ("lease_exhausted", "budget_exhausted")
                break
        assert codes[0] == 200
        assert codes[-1] == 402
        status = h.gateway.governance.book.status(f"lease:{lease['id']}")
        assert int(str(status["spent_nusd"])) <= 4_000_000
        local = {
            "model": "fake/small",
            "messages": [{"role": "user", "content": "free"}],
            "switchyard": {"lease_id": lease["id"]},
        }
        assert (await h.client.post("/v1/chat/completions", json=local)).status_code == 200
        closed = (await h.client.post(f"/v1/leases/{lease['id']}/close")).json()
        calls = codes.count(200) + 1
        assert closed["summary"]["requests"] == calls
        assert closed["summary"]["text"].endswith(f"across {calls} calls, {1 / calls:.0%} local")
        after = await h.client.post("/v1/chat/completions", json=local)
        assert after.status_code == 402
        read = (await h.client.get(f"/v1/leases/{lease['id']}")).json()
        assert read["state"] == "closed"


async def test_a_big_lease_waits_for_its_approval(tmp_path: Path) -> None:
    overrides = {
        "approvals": {"rules": [{"name": "big-lease", "when": {"lease_max_usd_gt": 1.0}}]},
        "apps": {"default": dict(OPEN)},
    }
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        lease = (await h.client.post("/v1/leases", json={"max_usd": 5.0, "ttl_s": 600})).json()
        assert lease["state"] == "pending_approval"
        body = {**LARGE, "switchyard": {"lease_id": lease["id"]}}
        waiting = await h.client.post("/v1/chat/completions", json=body)
        assert waiting.status_code == 403
        assert waiting.json()["switchyard"]["approval_id"] == lease["approval_id"]
        h.gateway.governance.approvals.decide(
            lease["approval_id"], approve=True, decider="human:test"
        )
        assert (await h.client.post("/v1/chat/completions", json=body)).status_code == 200


async def test_a_runaway_loop_continues_only_with_an_approval(tmp_path: Path) -> None:
    overrides = {
        "apps": {
            "default": {
                "loop_guard": True,
                "limits": {"rpm": None, "tpm": None, "concurrent": None},
            }
        }
    }
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        body = {
            "model": "fake/small",
            "messages": [{"role": "user", "content": "again"}],
            "switchyard": {"session_id": "s1"},
        }
        codes = [
            (await h.client.post("/v1/chat/completions", json=body)).status_code for _ in range(5)
        ]
        assert codes[:4] == [200] * 4
        looped = await h.client.post("/v1/chat/completions", json=body)
        assert looped.status_code == 403
        approval_id = looped.json()["switchyard"]["approval_id"]
        h.gateway.governance.approvals.decide(approval_id, approve=True, decider="human:test")
        resumed = await h.client.post(
            "/v1/chat/completions",
            json={**body, "switchyard": {"session_id": "s1", "approval_id": approval_id}},
        )
        assert resumed.status_code == 200


async def test_a_spent_budget_that_blocks_refuses_with_402(tmp_path: Path) -> None:
    overrides = {
        "budgets": [
            {
                "id": "tiny",
                "scope": "app:default",
                "period": "day",
                "limit_usd": 0.0001,
                "on_hard": "block",
                "count_synthetic": True,
            }
        ],
        "apps": {"default": dict(OPEN)},
    }
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        refused = await h.client.post("/v1/chat/completions", json=LARGE)
        assert refused.status_code == 402
        assert refused.json()["error"]["code"] == "budget_exhausted"
        local = await h.client.post("/v1/chat/completions", json={**LARGE, "model": "fake/small"})
        assert local.status_code == 200
        admin = await h.client.put("/admin/budgets/tiny", json={"limit_usd": 1.0})
        assert admin.status_code == 200
        assert (await h.client.post("/v1/chat/completions", json=LARGE)).status_code == 200
        audit = (await h.client.get("/admin/audit")).json()
        assert audit["first_broken"] is None
        assert audit["data"][0]["action"] == "budget.limit"


async def test_200_concurrent_requests_stay_inside_a_budget_that_fits_50(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, overrides={"apps": {"default": dict(OPEN)}}) as h:
        gov = h.gateway.governance
        gov.book.add(
            Budget(
                id="fifty",
                scope="app:default",
                period="day",
                limit_nusd=10**15,
                count_synthetic=True,
            )
        )
        assert (await h.client.post("/v1/chat/completions", json=LARGE)).status_code == 200
        worst = max(
            int(r["amount_nusd"])
            for r in gov.store.query(
                "SELECT amount_nusd FROM budget_events WHERE kind = 'reserve' AND budget_id = 'fifty'"
            )
        )
        limit = int(str(gov.book.status("fifty")["spent_nusd"])) + 50 * worst
        gov.book.set_limit("fifty", limit, "test")

        async def call(i: int) -> int:
            body = {**LARGE, "messages": [{"role": "user", "content": f"task {i:03d}"}]}
            return (await h.client.post("/v1/chat/completions", json=body)).status_code

        codes = await asyncio.wait_for(asyncio.gather(*(call(i) for i in range(200))), timeout=120)
        assert set(codes) <= {200, 402}
        status = gov.book.status("fifty")
        assert status["reserved_nusd"] == 0
        assert int(str(status["spent_nusd"])) <= limit
        assert codes.count(200) >= 50


async def test_policy_stages_promote_only_with_gate_reports_and_roll_back_at_once(
    tmp_path: Path,
) -> None:
    async with gateway_harness(tmp_path, overrides={"lifecycle": {"canary": {"share": 1.0}}}) as h:
        gov = h.gateway.governance
        live = gov.registry.live("balanced")
        assert live is not None
        candidate = {**live.config, "lambda": {"init": 400.0, "min": 1.0, "max": 5000.0}}
        version = gov.registry.register("balanced", candidate, "human:test").version
        refused = await h.client.post("/admin/policies/balanced/promote", json={"version": version})
        assert refused.status_code == 400
        assert "no offline gate report" in refused.json()["error"]["message"]
        assert (
            await h.client.post("/admin/policies/balanced/canary", json={"version": version})
        ).status_code == 200
        routed = await h.client.post(
            "/v1/chat/completions",
            json={
                "model": "switchyard/auto",
                "messages": [{"role": "user", "content": "hi"}],
                "switchyard": {"include_trace": True},
            },
        )
        assert routed.headers["x-switchyard-policy-stage"] == "canary"
        assert routed.json()["switchyard"]["decision"]["policy"]["version"] == version
        for gate, report in (
            ("offline", {"passed": True}),
            ("shadow", {"passed": True, "requests": 600}),
            ("canary", {"passed": True}),
        ):
            gov.registry.add_report("balanced", version, gate, report, "human:test")
        promoted = await h.client.post(
            "/admin/policies/balanced/promote", json={"version": version}
        )
        assert promoted.json() == {"name": "balanced", "version": version, "stage": "live"}
        back = await h.client.post("/admin/policies/balanced/rollback")
        assert back.json()["version"] == live.version
        assert gov.stages["balanced"].live is not None
        assert gov.stages["balanced"].live[0] == live.version


async def test_a_shadow_version_decides_without_serving(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        gov = h.gateway.governance
        live = gov.registry.live("balanced")
        assert live is not None
        shadow = gov.registry.register(
            "balanced", {**live.config, "lambda": {"init": 9000.0, "min": 1.0, "max": 10000.0}}, "x"
        )
        gov.registry.shadow("balanced", shadow.version, "x")
        gov.refresh()
        resp = await h.client.post(
            "/v1/chat/completions",
            json={"model": "switchyard/auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 200
        await h.gateway.ledger.flush()
        ledger = sqlite3.connect(h.gateway.config.storage.db_url.split("///", 1)[1])
        rows = ledger.execute("SELECT version, agrees FROM shadow_decisions").fetchall()
        assert [r[0] for r in rows] == [shadow.version]
        assert not gov.store.query("SELECT name FROM sqlite_master WHERE name = 'shadow_decisions'")


async def test_the_gateway_learns_its_traffic_curve_after_a_week(tmp_path: Path) -> None:
    from datetime import UTC, datetime, timedelta

    async with gateway_harness(tmp_path, overrides={"apps": {"default": dict(OPEN)}}) as h:
        gw = h.gateway
        assert await gw._traffic_curve() == []
        assert (
            await h.client.post("/v1/chat/completions", json={**LARGE, "model": "fake/small"})
        ).status_code == 200
        await gw.ledger.flush()
        assert await gw._traffic_curve() == []
        db = gw.config.storage.db_url.split("///", 1)[1]
        # A request on a Monday at least eight days ago gives the ledger a week of history. Its
        # hour is twelve away from now, because the request just sent also counts, and when the
        # test ran on a Monday at 09:00, the hour this one used to take, both fell in one bucket.
        now = datetime.now(UTC)
        hour = (now.hour + 12) % 24
        monday = now.replace(hour=hour, minute=0, second=0, microsecond=0) - timedelta(days=8)
        while monday.weekday() != 0:
            monday -= timedelta(days=1)
        stamp = monday.isoformat(timespec="milliseconds").replace("+00:00", "Z")
        with sqlite3.connect(db) as conn:
            conn.execute(
                "INSERT INTO requests (id, received_at, app, key_id, inbound, requested_model, stream, sensitivity, "
                "catalog_version, config_hash, cache_result, status, http_status) "
                "VALUES ('old', ?, 'default', 'none', 'openai_chat', 'fake/small', 0, 'internal', 'v', 'h', 'miss', 'ok', 200)",
                (stamp,),
            )
        curve = await gw._traffic_curve()
        assert len(curve) == 168
        assert curve[hour] == 1.0
        assert sum(curve) == 2.0
