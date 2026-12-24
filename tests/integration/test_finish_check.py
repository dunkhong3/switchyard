"""A session that a cheap model ends too early goes on with the strong one, through the gateway (M33).

A fake answers in words as soon as it has a tool's result, which is what a
model does when it wants to end its session, so every session here reaches
that point at its second request.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from sqlalchemy import select

from support.gateway import FAST_PROFILE, GatewayHarness, gateway_harness
from support.sessions import FINE, Session
from switchyard.cli.explain_cmd import load_rows
from switchyard.core.clock import Deadline
from switchyard.core.errors import UpstreamServerError
from switchyard.core.types import CanonicalResponse
from switchyard.providers.base import ProviderRequest
from switchyard.providers.fake.provider import FakeProvider
from switchyard.routing.trace import render_explain
from switchyard.telemetry.ledger.schema import attempts, decisions, verifier_results

OFF = dict.fromkeys(("tool_errors", "invalid_calls", "repeated_calls", "retries"))


def app(**escalation: Any) -> dict[str, Any]:
    """An app that starts its sessions on the cheap fake, with every sign of trouble off."""
    check = {"model": "fake/large"}
    settings = {"enabled": True, "model": "fake/large", **OFF, "steps_factor": None}
    return {
        "apps": {
            "default": {
                "policy": "economy",
                "quality_floor": 0.3,
                "cache": {"exact": False, "semantic": False},
                "loop_guard": False,
                "escalation": {**settings, "finish_check": check, **escalation},
            }
        }
    }


def saying(tmp_path: Path, unfinished: float) -> Path:
    """A profile whose strong fake calls this share of the sessions it checks unfinished."""
    profile = yaml.safe_load(FAST_PROFILE.read_text())
    profile["models"]["fake/large"]["judge"]["unfinished_rate"] = unfinished
    path = tmp_path / f"profile-{unfinished}.yaml"
    path.write_text(yaml.safe_dump(profile))
    return path


async def at_its_end(h: GatewayHarness, name: str = "agent-1") -> Session:
    """A session whose cheap model has called a tool and now has the result."""
    session = Session(h.client, name)
    first = await session.send()
    assert first.headers["x-switchyard-model"] == "fake/small"
    assert first.json()["choices"][0]["finish_reason"] == "tool_calls"
    session.tool_step(FINE)
    return session


async def rows(h: GatewayHarness, table: Any, resp: httpx.Response) -> list[dict[str, Any]]:
    await h.gateway.ledger.flush()
    wanted = table.c.request_id == resp.headers["x-switchyard-request-id"]
    async with h.gateway.db.connect() as conn:
        found = (await conn.execute(select(table).where(wanted))).mappings().all()
    return [dict(row) for row in found]


async def test_a_session_that_ends_too_early_moves_and_keeps_the_strong_model(
    tmp_path: Path,
) -> None:
    async with gateway_harness(tmp_path, overrides=app(), profile=saying(tmp_path, 1.0)) as h:
        lease = (await h.client.post("/v1/leases", json={"max_usd": 1.0, "ttl_s": 600})).json()
        s = await at_its_end(h)
        s.controls["lease_id"] = lease["id"]
        moved = await s.send(include_trace=True)
        assert moved.headers["x-switchyard-model"] == "fake/large"
        assert moved.headers["x-switchyard-escalated"] == "unfinished"
        # The first answer, its check and the strong model's own are one request with one cost.
        tried = await rows(h, attempts, moved)
        assert [(a["step"], a["model"]) for a in tried] == [
            (0, "fake/small"),
            (1, "fake/large"),
            (2, "fake/large"),
        ]
        cost = sum(a["cost_nusd"] for a in tried) / 1e9
        assert float(moved.headers["x-switchyard-cost-usd"]) == pytest.approx(cost)
        (checked,) = await rows(h, verifier_results, moved)
        assert (checked["verifier"], checked["passed"], checked["score"]) == ("finish_check", 0, 0)
        assert json.loads(checked["details_json"])["verdict"] == "unfinished"
        assert moved.json()["switchyard"]["finish_check"]["verdict"] == "unfinished"
        assert (await rows(h, decisions, moved))[0]["escalation"] == "unfinished"
        found = await load_rows(
            h.gateway.config.storage.db_url, moved.headers["x-switchyard-request-id"]
        )
        assert found[0] is not None
        assert found[1] is not None
        shown = render_explain(*found)
        assert "moved to fake/large, because the finish check found its work unfinished" in shown
        s.tool_step(FINE)
        held = await s.send()
        assert held.headers["x-switchyard-model"] == "fake/large"
        assert held.headers["x-switchyard-escalated"] == "held; unfinished"
        # The strong model may end the session, so nothing checks its answers.
        assert len(await rows(h, attempts, held)) == 1
        closed = (await h.client.post(f"/v1/leases/{lease['id']}/close")).json()
        assert closed["summary"]["escalations"] == 1


async def test_a_finished_session_ends_with_the_cheap_model_s_own_answer(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, overrides=app(), profile=saying(tmp_path, 0.0)) as h:
        s = await at_its_end(h)
        done = await s.send()
        assert done.headers["x-switchyard-model"] == "fake/small"
        assert "x-switchyard-escalated" not in done.headers
        assert [a["step"] for a in await rows(h, attempts, done)] == [0, 1]
        (checked,) = await rows(h, verifier_results, done)
        assert (checked["passed"], checked["score"]) == (1, 1)
        # An answer that calls a tool ends nothing, and neither does one that was offered none.
        first = await Session(h.client, "agent-2").send()
        assert len(await rows(h, attempts, first)) == 1
        body = {"model": "switchyard/auto", "messages": s.messages[:1], "max_tokens": 32}
        plain = await h.client.post("/v1/chat/completions", json=body)
        assert len(await rows(h, attempts, plain)) == 1


async def test_a_stream_is_checked_as_a_whole_before_its_first_token(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, overrides=app(), profile=saying(tmp_path, 1.0)) as h:
        s = await at_its_end(h)
        body = {
            "model": "switchyard/auto",
            "messages": s.messages,
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "lookup", "parameters": {"type": "object"}},
                }
            ],
            "stream": True,
            "switchyard": s.controls,
        }
        resp = await h.client.post("/v1/chat/completions", json=body)
        assert resp.headers["x-switchyard-model"] == "fake/large"
        assert resp.headers["x-switchyard-escalated"] == "unfinished"
        assert resp.text.rstrip().endswith("data: [DONE]")
        chunks = [json.loads(x[6:]) for x in resp.text.splitlines() if x.startswith("data: {")]
        assert {c["model"] for c in chunks if c.get("choices")} == {"fake/large"}


async def test_an_empty_answer_moves_the_session_without_asking_anyone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = FakeProvider.complete

    async def silent(
        self: FakeProvider, req: ProviderRequest, deadline: Deadline
    ) -> CanonicalResponse:
        resp = await original(self, req, deadline)
        if resp.model != "fake/small" or resp.message.tool_calls:
            return resp
        return resp.model_copy(update={"message": resp.message.model_copy(update={"parts": []})})

    async with gateway_harness(tmp_path, overrides=app(), profile=saying(tmp_path, 0.0)) as h:
        s = await at_its_end(h)
        monkeypatch.setattr(FakeProvider, "complete", silent)
        moved = await s.send()
        assert moved.headers["x-switchyard-escalated"] == "unfinished"
        assert [a["step"] for a in await rows(h, attempts, moved)] == [0, 2]


@pytest.mark.parametrize(
    ("escalation", "app_settings", "why"),
    [
        # A private session may be read by no paid backend, so nobody can check it.
        ({}, {"sensitivity": "private"}, "no backend may read the session"),
        # The strong model is not one that this app may use.
        (
            {"finish_check": {"model": "fake/small"}},
            {"allowed_models": ["fake/small"]},
            "the session could not move",
        ),
    ],
)
async def test_an_answer_goes_out_when_it_cannot_be_checked_or_moved(
    tmp_path: Path, escalation: dict[str, Any], app_settings: dict[str, Any], why: str
) -> None:
    overrides = app(**escalation)
    overrides["apps"]["default"].update(app_settings)
    profile = yaml.safe_load(saying(tmp_path, 1.0).read_text())
    profile["models"]["fake/small"]["judge"] = {"unfinished_rate": 1.0}
    path = tmp_path / "both.yaml"
    path.write_text(yaml.safe_dump(profile))
    async with gateway_harness(tmp_path, overrides=overrides, profile=path) as h:
        s = await at_its_end(h)
        for _ in range(2):
            kept = await s.send()
            assert kept.headers["x-switchyard-model"] == "fake/small"
            assert "x-switchyard-escalated" not in kept.headers
            (checked,) = await rows(h, verifier_results, kept)
            assert why in json.loads(checked["details_json"])["why"]
            s.tool_step(FINE)


async def test_the_strong_model_gets_what_the_cost_cap_leaves(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, overrides=app(), profile=saying(tmp_path, 1.0)) as h:
        shown = await (await at_its_end(h, "first")).send(include_trace=True)
        tried = await rows(h, attempts, shown)
        spent = sum(a["cost_nusd"] for a in tried if a["step"] < 2) / 1e9
        (strong,) = [
            c["cost_usd"]
            for c in shown.json()["switchyard"]["decision"]["candidates"]
            if c["model"] == "fake/large"
        ]
        assert spent > 0
        # Alone the strong model's answer would fit, but not on top of what is already spent.
        for name, cap, model in (
            ("tight", strong + spent / 2, "fake/small"),
            ("wide", strong + 2 * spent, "fake/large"),
        ):
            s = await at_its_end(h, name)
            s.controls["max_cost_usd"] = cap
            assert (await s.send()).headers["x-switchyard-model"] == model


async def test_a_check_that_fails_lets_the_answer_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = FakeProvider.complete

    async def down(
        self: FakeProvider, req: ProviderRequest, deadline: Deadline
    ) -> CanonicalResponse:
        if req.upstream_model == "fake/large":
            raise UpstreamServerError("the checking model is down", backend_id=self.id)
        return await original(self, req, deadline)

    async with gateway_harness(tmp_path, overrides=app(), profile=saying(tmp_path, 1.0)) as h:
        s = await at_its_end(h)
        monkeypatch.setattr(FakeProvider, "complete", down)
        kept = await s.send()
        assert kept.headers["x-switchyard-model"] == "fake/small"
        (checked,) = await rows(h, verifier_results, kept)
        assert (checked["passed"], checked["score"]) == (None, 1)
        assert "UpstreamServerError" in json.loads(checked["details_json"])["why"]


async def test_a_move_that_needs_an_approval_does_not_happen(tmp_path: Path) -> None:
    overrides = app(finish_check={"model": "fake/small"})
    rule = {"name": "dear", "when": {"model_glob": "fake/large"}}
    overrides["approvals"] = {"rules": [rule]}
    profile = yaml.safe_load(FAST_PROFILE.read_text())
    profile["models"]["fake/small"]["judge"] = {"unfinished_rate": 1.0}
    path = tmp_path / "small.yaml"
    path.write_text(yaml.safe_dump(profile))
    async with gateway_harness(tmp_path, overrides=overrides, profile=path) as h:
        s = await at_its_end(h)
        kept = await s.send()
        assert kept.headers["x-switchyard-model"] == "fake/small"
        (checked,) = await rows(h, verifier_results, kept)
        assert "needs an approval for fake/large" in json.loads(checked["details_json"])["why"]
        # The session is not held on a model it never reached, so it goes on as before.
        s.tool_step(FINE)
        assert (await s.send()).headers["x-switchyard-model"] == "fake/small"
