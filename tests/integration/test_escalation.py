"""An agent session in trouble moves to the strong model and holds it, through the gateway (M28)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import select

from support.gateway import gateway_harness
from switchyard.cli.explain_cmd import load_rows
from switchyard.routing.trace import render_explain
from switchyard.telemetry.ledger.schema import decisions

LOOKUP = {
    "type": "function",
    "function": {
        "name": "lookup",
        "parameters": {
            "type": "object",
            "properties": {"order": {"type": "integer"}},
            "required": ["order"],
        },
    },
}


def app(**escalation: Any) -> dict[str, Any]:
    """An app that starts every session on the cheap fake and moves it to the strong one."""
    settings = {"enabled": True, "model": "fake/large", "tool_errors": 2, **escalation}
    return {
        "apps": {
            "default": {
                "policy": "economy",
                "quality_floor": 0.3,
                "cache": {"exact": False, "semantic": False},
                "loop_guard": False,
                "escalation": settings,
            }
        }
    }


class Session:
    """A client that grows one conversation with a tool call and its result at each step."""

    def __init__(self, client: httpx.AsyncClient, name: str, lease: str | None = None) -> None:
        self.client = client
        self.controls: dict[str, Any] = {"session_id": name}
        if lease is not None:
            self.controls["lease_id"] = lease
        self.messages: list[dict[str, Any]] = [{"role": "user", "content": "Refund order 3001."}]
        self.steps = 0

    async def send(self, n: int = 1, **controls: Any) -> httpx.Response:
        body = {
            "model": "switchyard/auto",
            "messages": self.messages,
            "tools": [LOOKUP],
            "temperature": 0,
            "max_tokens": 64,
            "n": n,
            "switchyard": {**self.controls, **controls},
        }
        resp = await self.client.post("/v1/chat/completions", json=body)
        assert resp.status_code == 200, resp.text
        return resp

    def tool_step(self, result: str) -> None:
        self.steps += 1
        call = {
            "id": f"c{self.steps}",
            "type": "function",
            "function": {"name": "lookup", "arguments": json.dumps({"order": 3000 + self.steps})},
        }
        self.messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
        self.messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})


TIMED_OUT = '{"error": "the tracking service timed out, so try again"}'
FINE = '{"status": "delivered"}'


async def escalations(h: Any) -> dict[str, str | None]:
    await h.gateway.ledger.flush()
    async with h.gateway.db.connect() as conn:
        rows = (await conn.execute(select(decisions))).mappings().all()
    return {str(r["request_id"]): r["escalation"] for r in rows}


async def test_a_session_moves_to_the_strong_model_after_two_errors_and_holds_it(
    tmp_path: Path,
) -> None:
    async with gateway_harness(tmp_path, overrides=app()) as h:
        lease = (await h.client.post("/v1/leases", json={"max_usd": 1.0, "ttl_s": 600})).json()
        s = Session(h.client, "agent-1", lease["id"])
        first = await s.send()
        assert first.headers["x-switchyard-model"] == "fake/small"
        assert "x-switchyard-escalated" not in first.headers
        s.tool_step(TIMED_OUT)
        once = await s.send()
        assert once.headers["x-switchyard-model"] == "fake/small"
        s.tool_step(TIMED_OUT)
        moved = await s.send()
        assert moved.headers["x-switchyard-model"] == "fake/large"
        assert moved.headers["x-switchyard-escalated"] == "tool_errors 2/2"
        s.tool_step(FINE)
        held = await s.send()
        assert held.headers["x-switchyard-model"] == "fake/large"
        assert held.headers["x-switchyard-escalated"] == "held; tool_errors 2/2"
        ids = [r.headers["x-switchyard-request-id"] for r in (first, moved, held)]
        found = await escalations(h)
        assert [found[i] for i in ids] == [None, "tool_errors 2/2", "held"]
        req, trace, tries = await load_rows(h.gateway.config.storage.db_url, ids[1])
        assert req is not None
        assert trace is not None
        shown = render_explain(req, trace, tries)
        assert "The session moved to fake/large, because tool_errors 2/2" in shown
        closed = (await h.client.post(f"/v1/leases/{lease['id']}/close")).json()
        assert closed["summary"]["escalations"] == 1
        # Another session of the same app starts on the cheap model again.
        other = await Session(h.client, "agent-2").send()
        assert other.headers["x-switchyard-model"] == "fake/small"


async def test_a_hold_ends_after_its_steps_and_new_trouble_is_needed_to_move_again(
    tmp_path: Path,
) -> None:
    overrides = app(hold_steps=2)
    # Stickiness would keep the strong model once the hold ends, so it is off here.
    overrides["apps"]["default"]["switch_margin"] = -1.0
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        s = Session(h.client, "agent-1")
        s.tool_step(TIMED_OUT)
        s.tool_step(TIMED_OUT)
        models = []
        for _ in range(4):
            models.append((await s.send()).headers["x-switchyard-model"])
            s.tool_step(FINE)
        assert models == ["fake/large", "fake/large", "fake/small", "fake/small"]
        s.tool_step(TIMED_OUT)
        s.tool_step(TIMED_OUT)
        assert (await s.send()).headers["x-switchyard-model"] == "fake/large"


async def test_a_resent_request_counts_as_a_retry(tmp_path: Path) -> None:
    overrides = app(retries=1, tool_errors=None)
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        s = Session(h.client, "agent-1")
        assert (await s.send()).headers["x-switchyard-model"] == "fake/small"
        again = await s.send()
        assert again.headers["x-switchyard-model"] == "fake/large"
        assert again.headers["x-switchyard-escalated"] == "retries 1/1"


async def test_dry_runs_and_extra_answers_are_not_retries(tmp_path: Path) -> None:
    # Regression: each of these repeats the conversation, so each counted as the client asking
    # again, and a single request for three answers moved its session to the strong model.
    async with gateway_harness(tmp_path, overrides=app(retries=1, tool_errors=None)) as h:
        s = Session(h.client, "agent-1")
        for _ in range(2):
            await s.send(dry_run=True)
        first = await s.send(n=3)
        assert len(first.json()["choices"]) == 3
        assert first.headers["x-switchyard-model"] == "fake/small"
        (session,) = h.gateway.sessions._sessions.values()
        assert session.retries == 0
        again = await s.send()
        assert again.headers["x-switchyard-escalated"] == "retries 1/1"


async def test_a_dry_run_neither_moves_a_session_nor_ends_its_hold(tmp_path: Path) -> None:
    overrides = app(hold_steps=1)
    overrides["apps"]["default"]["switch_margin"] = -1.0
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        s = Session(h.client, "agent-1")
        s.tool_step(TIMED_OUT)
        s.tool_step(TIMED_OUT)
        await s.send(dry_run=True)
        (session,) = h.gateway.sessions._sessions.values()
        assert session.escalated_to is None
        assert (await s.send()).headers["x-switchyard-model"] == "fake/large"
        assert session.escalated_to == "fake/large"
        # The hold of one step is over, which only a real request may act on.
        await s.send(dry_run=True)
        assert session.escalated_to == "fake/large"
        s.tool_step(FINE)
        assert (await s.send()).headers["x-switchyard-model"] == "fake/small"
        assert session.escalated_to is None


async def test_escalation_is_off_unless_the_app_turns_it_on(tmp_path: Path) -> None:
    overrides = app()
    overrides["apps"]["default"]["escalation"]["enabled"] = False
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        s = Session(h.client, "agent-1")
        for _ in range(4):
            s.tool_step(TIMED_OUT)
        resp = await s.send()
        assert resp.headers["x-switchyard-model"] == "fake/small"
        assert "x-switchyard-escalated" not in resp.headers
