"""E6 and E7 over AgentLoop and captured sessions, as dry runs on fakes, and the switch for cache plans (M16)."""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from support.gateway import FAST_PROFILE, fake_config, gateway_harness
from switchyard.agentloop.hard import hard_tasks
from switchyard.agentloop.tasks import load_tasks
from switchyard.bench.agents import E6_VARIANTS, _paid, e7_arms, run_e6, run_e7
from switchyard.bench.replay import (
    Captured,
    Replay,
    Session,
    SessionResult,
    agrees,
    captured_sessions,
)
from switchyard.core.config import SwitchyardConfig
from switchyard.core.errors import SpendRefused
from switchyard.cost.catalog import load_catalog
from switchyard.execution.gateway import Wiring
from switchyard.execution.records import decompress
from switchyard.providers.fake.engine import FakeEngine
from switchyard.providers.fake.profile import load_profile
from switchyard.providers.fake.server import create_fake_app
from switchyard.telemetry.ledger.db import sqlite_path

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
    assert set(arms) == {"always_frontier", "balanced", "economy", "cascade"}
    assert skipped["always_local_medium"] == "no model was named"
    _, skipped = e7_arms(
        config, frontier="fake/large", local_medium="fake/small", cascade="balanced"
    )
    assert "not a cascade policy" in skipped["cascade"]
    assert skipped["always_cheap"] == "no model was named"
    arms, _ = e7_arms(
        config,
        frontier="fake/large",
        local_medium=None,
        cascade="agent-cascade",
        cheap="fake/small",
    )
    assert arms["always_cheap"] == {"model": "fake/small", "policy": None}


def test_a_run_that_reaches_a_paid_model_is_marked_paid() -> None:
    paid = {"providers": [{"id": "fake-api", "kind": "fake", "simulate_paid": True}]}
    config = fake_config(Path("unused"), overrides=paid)
    assert _paid(config, ["fake/small", "fake/large"])
    assert not _paid(config, ["fake/small"])
    assert not _paid(fake_config(Path("unused")), ["fake/large"])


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
    manifest = json.loads(
        (tmp_path / "results" / "e7" / summary["run_id"] / "manifest.json").read_text()
    )
    assert "paid" not in manifest["settings"]
    arms = {row["arm"]: row for row in summary["metrics"]["arms"]}
    assert set(arms) == {"always_frontier", "always_local_medium", "balanced", "economy", "cascade"}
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


AGENT_APP = {
    "capture": True,
    "loop_guard": False,
    "cache": {"exact": False, "semantic": False},
    "limits": {"rpm": None, "tpm": None, "concurrent": None},
}
GET_SERVICE = {
    "type": "function",
    "function": {
        "name": "get_service",
        "parameters": {"type": "object", "properties": {"host": {"type": "string"}}},
    },
}
SINCE = timedelta(days=1)


async def capture(
    tmp_path: Path,
    sessions: dict[str, list[str]],
    labels: dict[str, str],
    model: str = "fake/large",
    **controls: Any,
) -> tuple[SwitchyardConfig, dict[str, list[str]]]:
    """Run each session's steps as the app 'lha', then label every step of the sessions named in labels."""
    overrides = {"apps": {"lha": AGENT_APP}, "policies": CASCADE}
    ids: dict[str, list[str]] = {}
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        for session, hosts in sessions.items():
            messages: list[dict[str, Any]] = [{"role": "user", "content": f"Audit {hosts}."}]
            for n, host in enumerate(hosts):
                body = {
                    "model": model,
                    "messages": messages,
                    "tools": [GET_SERVICE],
                    "tool_choice": "required",
                    "switchyard": {
                        "session_id": session,
                        "task": "tool_step",
                        "tags": {"lha_task": "audit"},
                        **controls,
                    },
                }
                sent = await h.client.post(
                    "/v1/chat/completions", json=body, headers={"x-switchyard-app": "lha"}
                )
                assert sent.status_code == 200, sent.text
                ids.setdefault(session, []).append(sent.headers["x-switchyard-request-id"])
                call = sent.json()["choices"][0]["message"]["tool_calls"][0]
                result = json.dumps({"host": host, "replicas": n + 2})
                # The fakes answer a tool result in words, so a user turn asks for the next call.
                messages = [
                    *messages,
                    {"role": "assistant", "content": None, "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": call["id"], "content": result},
                    {"role": "user", "content": "Read the next host."},
                ]
        for session, label in labels.items():
            for request_id in ids[session]:
                body = {"request_id": request_id, "label": label, "source": "verifier"}
                assert (await h.client.post("/v1/feedback", json=body)).status_code == 200
        await h.gateway.ledger.flush()
        config = h.gateway.config
    return config, ids


async def test_captured_sessions_come_back_in_order_with_the_verifiers_verdicts(
    tmp_path: Path,
) -> None:
    sessions = {"s-1": ["host-1", "host-2"], "s-2": ["host-3", "host-4"], "s-3": ["host-5"]}
    config, ids = await capture(tmp_path, sessions, {"s-1": "accept", "s-2": "reject"})
    found = captured_sessions(config, "lha", datetime.now(UTC) - SINCE)
    # The third session was never judged, so it has no verdict to score against.
    assert [s.id for s in found] == ["s-1", "s-2"]
    accepted, rejected = found
    assert [step.request_id for step in accepted.steps] == ids["s-1"]
    assert [step.scored for step in accepted.steps] == [True, True]
    assert [step.verdict for step in rejected.steps] == ["reject", "reject"]
    assert not any(step.scored for step in rejected.steps)
    assert accepted.kind == "lha_task=audit"
    second = accepted.steps[1]
    assert "model" not in second.body
    assert [m["role"] for m in second.body["messages"]] == ["user", "assistant", "tool", "user"]
    assert second.task == "tool_step"
    assert json.loads(second.reference)[0]["name"] == "get_service"
    drawn = captured_sessions(config, "lha", datetime.now(UTC) - SINCE, limit=1, seed=3)
    assert len(drawn) == 1
    assert drawn == captured_sessions(config, "lha", datetime.now(UTC) - SINCE, limit=1, seed=3)


async def test_e7_replays_captured_sessions_under_every_arm_as_a_dry_run(tmp_path: Path) -> None:
    sessions = {"s-1": ["host-1", "host-2"], "s-2": ["host-3", "host-4"]}
    config, _ = await capture(tmp_path, sessions, {"s-1": "accept", "s-2": "reject"})
    replay = Captured("lha", captured_sessions(config, "lha", datetime.now(UTC) - SINCE))
    summary = await run_e7(
        config,
        load_catalog(config.catalog),
        [],
        root=tmp_path / "results",
        frontier="fake/large",
        local_medium="fake/small",
        cascade="agent-cascade",
        captured=replay,
    )
    assert summary["status"] == "dry_run"
    assert summary["metrics"]["arms"] == []
    captured = summary["metrics"]["captured"]
    assert (captured["app"], captured["sessions"], captured["steps"], captured["scored"]) == (
        "lha",
        2,
        4,
        2,
    )
    arms = {row["arm"]: row for row in captured["arms"]}
    assert set(arms) == {"always_frontier", "always_local_medium", "balanced", "economy", "cascade"}
    for row in arms.values():
        # Only the accepted session's two steps are scored, and each arm had its own lease.
        assert (row["sessions"], row["steps"], row["scored"], row["errors"]) == (2, 4, 2, 0)
        assert 0 <= row["agreed"] <= 2
        # These steps end in plain tool calls, so none is judged by its outcome.
        assert (row["checked"], row["verified"]) == (0, 0)
        assert row["lease"]["requests"] >= 4
        assert set(row["by_kind"]) == {"lha_task=audit"}
    folder = tmp_path / "results" / "e7" / summary["run_id"]
    assert (folder / "agreement_vs_cost.png").exists()
    assert not (folder / "success_vs_cost.png").exists()
    report = (folder / "report.md").read_text()
    assert "| always_frontier | 2 | 2 |" in report
    # The summary and the report keep counts and rates, never a captured session's content.
    for text in (report, (folder / "summary.json").read_text()):
        assert "s-1" not in text
        assert "host-1" not in text
    assert "s-1" in (folder / "raw.jsonl").read_text()


async def test_a_refused_call_ends_its_arm_and_keeps_what_it_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: one routed call whose worst case did not fit in the arm's cap raised out
    # of E7 and lost every arm that had finished, where it should end that arm alone.
    sessions = {"s-1": ["host-1", "host-2"], "s-2": ["host-3", "host-4"]}
    config, _ = await capture(tmp_path, sessions, {"s-1": "accept", "s-2": "reject"})
    replay = Captured("lha", captured_sessions(config, "lha", datetime.now(UTC) - SINCE))
    original = Replay.run_session
    calls = 0

    async def refuse_the_second(self: Replay, session: Session, lease: str) -> SessionResult:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise SpendRefused("a call that may cost $0.70 does not fit in the $0.30 left")
        return await original(self, session, lease)

    monkeypatch.setattr(Replay, "run_session", refuse_the_second)
    summary = await run_e7(
        config,
        load_catalog(config.catalog),
        [],
        root=tmp_path / "results",
        frontier="fake/large",
        local_medium=None,
        cascade=None,
        captured=replay,
    )
    arms = {row["arm"]: row for row in summary["metrics"]["captured"]["arms"]}
    assert arms["always_frontier"]["sessions"] == 1
    assert "does not fit" in arms["always_frontier"]["stopped"]
    assert all(
        arms[a]["sessions"] == 2 and "stopped" not in arms[a] for a in ("balanced", "economy")
    )
    assert any("always_frontier stopped after 1 of its 2 sessions" in n for n in summary["notes"])


async def test_e6_replays_captured_sessions_under_every_caching_variant(tmp_path: Path) -> None:
    config, _ = await capture(tmp_path, {"s-1": ["host-1", "host-2", "host-3"]}, {"s-1": "accept"})
    replay = Captured("lha", captured_sessions(config, "lha", datetime.now(UTC) - SINCE))
    summary = await run_e6(
        config, load_catalog(config.catalog), [], root=tmp_path / "results", captured=replay
    )
    assert summary["status"] == "dry_run"
    assert "variants" not in summary["metrics"]
    captured = summary["metrics"]["captured"]
    names = [row["variant"] for row in captured["variants"]]
    assert names == ["no_cache_hints", *E6_VARIANTS]
    for row in captured["variants"][1:]:
        assert row["agreement_rate"]["value"] >= 0.0
        assert row["lease"]["requests"] == 3
    assert isinstance(captured["compaction_agreement_change"], float)
    folder = tmp_path / "results" / "e6" / summary["run_id"]
    assert (folder / "cost_waterfall_captured.png").exists()
    assert "| no_cache_hints |" in (folder / "report.md").read_text()


async def test_e6_replays_captured_sessions_on_any_virtual_model(tmp_path: Path) -> None:
    # Regression: only switchyard/auto counted as virtual, so switchyard/economy, which
    # long-horizon-agents routes with, was looked up as a configured model and raised.
    config, _ = await capture(tmp_path, {"s-1": ["host-1", "host-2"]}, {"s-1": "accept"})
    replay = Captured("lha", captured_sessions(config, "lha", datetime.now(UTC) - SINCE))
    summary = await run_e6(
        config,
        load_catalog(config.catalog),
        [],
        root=tmp_path / "results",
        model="switchyard/economy",
        captured=replay,
    )
    assert summary["status"] == "dry_run"
    assert all(
        row["lease"]["requests"] == 2 for row in summary["metrics"]["captured"]["variants"][1:]
    )


async def test_each_arm_opens_its_prompts_with_a_reference_of_its_own(tmp_path: Path) -> None:
    # Regression: every caching variant replayed the same requests one after another,
    # so a later variant read the prompt caches that an earlier one had just written.
    config, _ = await capture(tmp_path, {"s-1": ["host-1", "host-2"]}, {"s-1": "accept"})
    replay = Captured("lha", captured_sessions(config, "lha", datetime.now(UTC) - SINCE))
    await run_e6(
        config, load_catalog(config.catalog), [], root=tmp_path / "results", captured=replay
    )
    path = sqlite_path(config.storage.db_url)
    assert path is not None
    openings: dict[str, set[str]] = defaultdict(set)
    query = (
        "SELECT r.session_id, p.request_zst FROM requests r "
        "JOIN payloads p ON p.request_id = r.id WHERE r.app = 'eval'"
    )
    with sqlite3.connect(path) as conn:
        for session, blob in conn.execute(query):
            first = decompress(blob)["system"][0]["parts"][0]["text"]
            openings[session.split(":")[0]].add(first)
    assert len(openings) == len(E6_VARIANTS)
    firsts = [next(iter(texts)) for texts in openings.values()]
    assert all(len(texts) == 1 for texts in openings.values())
    assert len(set(firsts)) == len(E6_VARIANTS)
    assert all(text.startswith("Reference ") for text in firsts)


async def test_a_private_captured_session_never_leaves_the_machine_when_replayed(
    tmp_path: Path,
) -> None:
    sessions, labels = {"s-1": ["host-1", "host-2"]}, {"s-1": "accept"}
    config, _ = await capture(tmp_path, sessions, labels, "fake/small", sensitivity="private")
    replay = Captured("lha", captured_sessions(config, "lha", datetime.now(UTC) - SINCE))
    assert {step.sensitivity for step in replay.sessions[0].steps} == {"private"}
    summary = await run_e7(
        config,
        load_catalog(config.catalog),
        [],
        root=tmp_path / "results",
        frontier="fake/large",
        captured=replay,
    )
    arms = {row["arm"]: row for row in summary["metrics"]["captured"]["arms"]}
    # Pinning a private request to the API model is refused, and routing keeps it local.
    assert arms["always_frontier"]["errors"] == 2
    assert arms["balanced"]["errors"] == 0
    folder = tmp_path / "results" / "e7" / summary["run_id"]
    rows = [json.loads(line) for line in (folder / "raw.jsonl").read_text().splitlines()]
    balanced = [r for r in rows if r["arm"] == "balanced"]
    assert {m for r in balanced for m in r["models"]} == {"fake/small"}


async def test_e6_and_e7_need_something_to_run(tmp_path: Path) -> None:
    config = fake_config(tmp_path)
    catalog = load_catalog(config.catalog)
    with pytest.raises(ValueError):
        await run_e7(config, catalog, [], root=tmp_path)
    with pytest.raises(ValueError):
        await run_e6(config, catalog, [], root=tmp_path)


def test_an_answer_agrees_when_it_makes_the_same_calls_in_any_order() -> None:
    accepted = [
        {"name": "get_service", "arguments": {"host": "host-5", "replicas": 4}},
        {"name": "list_services", "arguments": {"host": "Host-5 "}},
    ]

    def answer(*calls: tuple[str, str]) -> dict[str, Any]:
        return {
            "tool_calls": [
                {"id": f"c{n}", "type": "function", "function": {"name": name, "arguments": args}}
                for n, (name, args) in enumerate(calls)
            ]
        }

    same = answer(
        ("list_services", '{"host": "host-5"}'),
        ("get_service", '{"replicas": 4.0, "host": "host-5"}'),
    )
    assert agrees(same, accepted)
    assert not agrees(answer(("get_service", '{"host": "host-5", "replicas": 4}')), accepted)
    wrong = answer(
        ("list_services", '{"host": "host-5"}'),
        ("get_service", '{"host": "host-6", "replicas": 4}'),
    )
    assert not agrees(wrong, accepted)
    assert not agrees(answer(("list_services", "{not json")), accepted[1:])
    assert not agrees({"content": "done"}, accepted)


async def test_e7_runs_the_escalation_arm_first_and_pairs_every_arm(tmp_path: Path) -> None:
    config = fake_config(tmp_path, overrides={"policies": CASCADE})
    tasks = hard_tasks(2, 2001, 5)
    summary = await run_e7(
        config,
        load_catalog(config.catalog),
        tasks,
        root=tmp_path / "results",
        frontier="fake/large",
        cheap="fake/small",
        cascade="agent-cascade",
        escalate="fake/large",
        escalation={"tool_errors": 1},
        order=["escalation", "always_cheap", "always_frontier"],
    )
    rows = summary["metrics"]["arms"]
    assert [r["arm"] for r in rows] == ["escalation", "always_cheap", "always_frontier"]
    skipped = summary["metrics"]["skipped"]
    assert skipped["cascade"] == "the run did not ask for it"
    escalation = rows[0]
    # The hard tier's tracking times out, so every session reports a tool error and moves.
    assert escalation["sessions_escalated"] == len(tasks)
    assert escalation["escalated_steps"] > 0
    assert set(escalation["paired"]) == {"always_cheap", "always_frontier"}
    assert escalation["paired"]["always_cheap"]["tasks"] == len(tasks)
    assert 0.0 <= escalation["paired"]["always_cheap"]["p"] <= 1.0
    assert set(rows[1]["paired"]) == {"always_frontier"}
    manifest = json.loads(
        (tmp_path / "results" / "e7" / summary["run_id"] / "manifest.json").read_text()
    )
    assert "'tool_errors': 1" in manifest["settings"]["arms"]
    assert "'enabled': True" in manifest["settings"]["arms"]


def test_the_cascade_arm_reads_the_escalation_arm_s_thresholds() -> None:
    config = fake_config(Path("unused"), overrides={"policies": CASCADE})
    arms, _ = e7_arms(
        config,
        frontier="fake/large",
        local_medium=None,
        cascade="agent-cascade",
        escalate="fake/large",
        escalation={"tool_errors": 3},
    )
    cascade = arms["cascade"]["app"]["escalation"]
    assert cascade["tool_errors"] == arms["escalation"]["app"]["escalation"]["tool_errors"] == 3
    assert cascade["enabled"] is False
    plain, _ = e7_arms(config, frontier="fake/large", local_medium=None, cascade="agent-cascade")
    assert "app" not in plain["cascade"]


def test_e7_refuses_an_arm_it_does_not_have() -> None:
    config = fake_config(Path("unused"), overrides={"policies": CASCADE})
    with pytest.raises(ValueError, match="no arm wishful"):
        e7_arms(
            config,
            frontier="fake/large",
            local_medium=None,
            cascade="agent-cascade",
            order=["wishful"],
        )


def paid_fakes(tmp_path: Path) -> SwitchyardConfig:
    """Fakes whose calls cost what the catalog says, as a paid model's would."""
    fake = {"kind": "fake", "profile_file": str(FAST_PROFILE), "simulate_paid": True}
    paid = {
        "providers": [
            {"id": "fake-local", **fake, "local": False},
            {"id": "fake-api", **fake},
        ]
    }
    return fake_config(tmp_path, overrides=paid)


async def test_an_arm_s_lease_is_as_large_as_its_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: every arm's lease was five dollars whatever its cap, so on 40 hard tasks the
    # escalation arm's lease ran out and refused its last sessions with 402 before its cap.
    monkeypatch.setenv("SWITCHYARD_ALLOW_PAID", "1")
    monkeypatch.setenv("SWITCHYARD_DEV_BUDGET_USD", "100")
    # The dev spend file is relative, so the run keeps its own rather than the real one.
    monkeypatch.chdir(tmp_path)
    config = paid_fakes(tmp_path)
    await run_e7(
        config,
        load_catalog(config.catalog),
        [t for t in load_tasks() if t.level == 1][:1],
        root=tmp_path / "results",
        frontier="fake/large",
        local_medium=None,
        cascade=None,
        max_usd=7.5,
        order=["always_frontier"],
    )
    governance = tmp_path / "switchyard.governance.db"
    with sqlite3.connect(governance) as conn:
        limits = [row[0] for row in conn.execute("SELECT max_nusd FROM leases")]
    assert limits == [7_500_000_000]


async def test_a_lease_that_runs_out_ends_its_arm_and_keeps_what_it_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: a call the lease refused with 402 failed its task as if the model had, and
    # every later task failed the same way, where it should end the arm with a note.
    monkeypatch.setenv("SWITCHYARD_ALLOW_PAID", "1")
    monkeypatch.setenv("SWITCHYARD_DEV_BUDGET_USD", "100")
    # The dev spend file is relative, so the run keeps its own rather than the real one.
    monkeypatch.chdir(tmp_path)
    config = paid_fakes(tmp_path)
    tasks = hard_tasks(3, 2001, 5)
    summary = await run_e7(
        config,
        load_catalog(config.catalog),
        tasks,
        root=tmp_path / "results",
        frontier="fake/large",
        local_medium=None,
        cascade=None,
        max_usd=5.0,
        lease_usd=0.02,
        order=["always_frontier"],
    )
    (arm,) = summary["metrics"]["arms"]
    assert arm["tasks"] < len(tasks)
    assert arm["stopped"].startswith("the gateway refused a call: 402")
    assert any(
        f"stopped after {arm['tasks']} of its {len(tasks)} tasks" in n for n in summary["notes"]
    )
