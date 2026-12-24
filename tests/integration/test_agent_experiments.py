"""E6 and E7 over AgentLoop and captured sessions, as dry runs on fakes, and the switch for cache plans (M16)."""

from __future__ import annotations

import functools
import json
import sqlite3
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from support.gateway import FAST_PROFILE, fake_config, gateway_harness
from switchyard.agentloop.hard import hard_tasks
from switchyard.agentloop.runner import AgentLoop, TaskResult
from switchyard.agentloop.tasks import Task, load_tasks
from switchyard.bench.agents import (
    E6_VARIANTS,
    _with_app,
    any_paid,
    e7_arms,
    paired,
    reference,
    run_e6,
    run_e7,
    to_beat,
    verdict,
)
from switchyard.bench.publish import PublishRefused, publish
from switchyard.bench.replay import (
    Captured,
    Replay,
    Session,
    SessionResult,
    agrees,
    captured_sessions,
    unreached,
)
from switchyard.bench.resume import finished
from switchyard.bench.resume import load as resume_from
from switchyard.bench.teach import teach
from switchyard.core.clock import Deadline
from switchyard.core.config import FinishCheckConfig, SwitchyardConfig
from switchyard.core.errors import SpendRefused, UpstreamServerError
from switchyard.core.types import CanonicalResponse
from switchyard.cost.catalog import load_catalog
from switchyard.execution.gateway import Wiring
from switchyard.execution.records import decompress
from switchyard.privacy.pii import kinds_in
from switchyard.providers.base import ProviderRequest
from switchyard.providers.fake.engine import FakeEngine
from switchyard.providers.fake.profile import load_profile
from switchyard.providers.fake.provider import FakeProvider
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
    assert any_paid(config, ["fake/small", "fake/large"])
    assert not any_paid(config, ["fake/small"])
    assert not any_paid(fake_config(Path("unused")), ["fake/large"])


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


@pytest.mark.parametrize(("unfinished", "moved"), [(1.0, 2), (0.0, 0)])
async def test_the_finish_check_s_arm_moves_a_session_only_when_its_check_says_so(
    tmp_path: Path, unfinished: float, moved: int
) -> None:
    raw = yaml.safe_load(FAST_PROFILE.read_text())
    raw["models"]["fake/small"].setdefault("judge", {})["unfinished_rate"] = unfinished
    profile = tmp_path / "profile.yaml"
    profile.write_text(yaml.safe_dump(raw))
    config = fake_config(tmp_path, profile=profile)
    tasks = hard_tasks(2, 2001, 1)
    summary = await run_e7(
        config,
        load_catalog(config.catalog),
        tasks,
        root=tmp_path / "results",
        cheap="fake/small",
        escalate="fake/large",
        finish=FinishCheckConfig(model="fake/small", rubric="finish_v2"),
        order=["finish_check", "fake/large"],
    )
    row = summary["metrics"]["arms"][0]
    # The hard tier's timeouts, which move every session of 'escalation', move none here.
    assert (row["arm"], row["tasks"], row["sessions_escalated"]) == ("finish_check", 2, moved)
    assert set(row["steps_by_model"]) == {"fake/small", *(["fake/large"] if moved else [])}
    assert row["steps_by_model"]["fake/small"] > 0
    assert (row["escalated_steps"] > 0) == bool(moved)
    manifest = json.loads(
        (tmp_path / "results" / "e7" / summary["run_id"] / "manifest.json").read_text()
    )
    assert "'rubric': 'finish_v2'" in manifest["settings"]["arms"]


def test_the_finish_check_s_arm_needs_a_check_and_two_models(tmp_path: Path) -> None:
    config = fake_config(tmp_path)
    two: dict[str, Any] = {"cheap": "fake/small", "escalate": "fake/large"}
    unknown = FinishCheckConfig(model="fake/none")
    cases: list[tuple[dict[str, Any], str]] = [
        (two, "it needs a check, a cheap model and a strong model"),
        ({"cheap": "fake/small", "finish": unknown}, "it needs a check, a cheap model and a"),
        ({**two, "finish": unknown}, "fake/none is not an enabled model"),
    ]
    for given, why in cases:
        arms, skipped = e7_arms(config, frontier=None, local_medium=None, cascade=None, **given)
        assert "finish_check" not in arms
        assert skipped["finish_check"].startswith(why)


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
    tasks = [t for t in load_tasks() if t.level == 1][:6]
    summary = await run_e7(
        config,
        load_catalog(config.catalog),
        tasks,
        root=tmp_path / "results",
        frontier="fake/large",
        local_medium=None,
        cascade=None,
        max_usd=5.0,
        # Room for one call's worst case and for a few tasks, so the arm stops partway.
        lease_usd=0.038,
        order=["always_frontier"],
    )
    (arm,) = summary["metrics"]["arms"]
    assert 0 < arm["tasks"] < len(tasks)
    raw = tmp_path / "results" / "e7" / summary["run_id"] / "raw.jsonl"
    assert all(json.loads(line)["stopped"] != "error" for line in raw.open())
    assert arm["stopped"].startswith("the gateway refused a call: 402")
    assert any(
        f"stopped after {arm['tasks']} of its {len(tasks)} tasks" in n for n in summary["notes"]
    )


async def test_an_arm_that_reaches_no_model_ends_without_failing_its_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: the computer slept during a paid run and woke without a network, and within
    # seconds the run had failed the 131 tasks it had left and called itself measured.
    monkeypatch.setattr("switchyard.bench.resume.loop_unchanged", lambda commit: True)
    config = fake_config(tmp_path)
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

    play = functools.partial(
        run_e7,
        config,
        load_catalog(config.catalog),
        tasks,
        frontier="fake/large",
        cheap="fake/small",
        order=["always_frontier", "always_cheap"],
    )
    with monkeypatch.context() as patch:
        patch.setattr(FakeProvider, "complete", until_the_network_goes)
        first = await play(root=tmp_path / "results")
    folder = tmp_path / "results" / "e7" / first["run_id"]
    frontier, cheap = first["metrics"]["arms"]
    assert 1 < frontier["tasks"] < len(tasks)
    assert cheap["tasks"] == 0
    for arm in (frontier, cheap):
        assert arm["stopped"].startswith("no model could be reached: 502 upstream_error")
        why = f"The arm {arm['arm']} stopped after {arm['tasks']} of its {len(tasks)} tasks"
        assert any(n.startswith(why) for n in first["notes"])
    rows = [json.loads(line) for line in (folder / "raw.jsonl").open()]
    assert [r["task"] for r in rows] == [t.id for t in tasks[: frontier["tasks"]]]
    assert all(r["stopped"] == "answer" for r in rows)
    clean_manifest(folder)
    second = await play(root=tmp_path / "again", resume=folder)
    assert [(a["tasks"], a.get("stopped")) for a in second["metrics"]["arms"]] == [(5, None)] * 2
    assert second["metrics"]["arms"][0]["kept"]["tasks"] == frontier["tasks"] - 1


async def test_a_session_that_its_model_ended_is_a_failed_task_to_every_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: a row named only the status of the refusal, so a model that wrote arguments
    # nobody could read looked like an outage, and teaching and resuming left its failure out.
    monkeypatch.setattr("switchyard.bench.resume.loop_unchanged", lambda commit: True)
    config = fake_config(tmp_path)
    catalog = load_catalog(config.catalog)
    tasks = [t for t in load_tasks() if t.level == 2][:3]
    original = AgentLoop._post

    async def refuse(self: AgentLoop, path: str, body: dict[str, Any]) -> httpx.Response:
        session = str((body.get("switchyard") or {}).get("session_id"))
        after_a_tool = any(m["role"] == "tool" for m in body.get("messages", []))
        if session.endswith(tasks[1].id) and after_a_tool:
            why = {"eliminated": {"fake/large": "tool_args_unparseable"}}
            error = {"code": "no_feasible_model", "message": "no model can take this"}
            return httpx.Response(422, json={"error": error, "switchyard": why})
        return await original(self, path, body)

    monkeypatch.setattr(AgentLoop, "_post", refuse)
    first = await run_e7(config, catalog, tasks, root=tmp_path / "r", order=["fake/large"])
    assert first["metrics"]["arms"][0]["tasks"] == len(tasks)
    folder = tmp_path / "r" / "e7" / first["run_id"]
    _, rows = finished(folder)
    assert [r["task"] for r in rows] == [t.id for t in tasks]
    assert rows[1]["refused"] == "422 no_feasible_model, no model can take this"
    assert (rows[1]["passed"], "refused" in rows[0]) == (False, False)
    clean_manifest(folder)
    models = {"frontier": None, "local_medium": None, "cascade": None}
    arms, _ = e7_arms(config, **models, order=["fake/large"])
    earlier = resume_from(folder, arms)
    assert len(earlier.rows["fake/large"]) == len(tasks)
    assert earlier.cut == {}
    taught = await teach(config, catalog, folder, ["fake/large"])
    assert (taught[0]["sessions"], taught[0]["solved"]) == (3, sum(r["passed"] for r in rows))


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


def clean_manifest(folder: Path) -> None:
    """Say that a test's run was made on a clean tree, which the tree under test may not be."""
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text())
    path.write_text(json.dumps({**manifest, "git": {"sha": "0123456789", "dirty": False}}))


async def test_a_stopped_run_is_carried_on_without_paying_for_its_tasks_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SWITCHYARD_ALLOW_PAID", "1")
    monkeypatch.setenv("SWITCHYARD_DEV_BUDGET_USD", "100")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("switchyard.bench.resume.loop_unchanged", lambda commit: True)
    config = paid_fakes(tmp_path)
    tasks = [t for t in load_tasks() if t.level == 1][:6]
    play = functools.partial(
        run_e7,
        config,
        load_catalog(config.catalog),
        tasks,
        root=tmp_path / "results",
        frontier="fake/large",
        cheap="fake/small",
        max_usd=5.0,
        order=["always_frontier", "always_cheap"],
    )
    # Room for one call's worst case and for a few tasks, so the arm stops partway.
    first = await play(lease_usd=0.038)
    stopped = {r["arm"]: r for r in first["metrics"]["arms"]}["always_frontier"]
    assert 1 < stopped["tasks"] < len(tasks)
    folder = tmp_path / "results" / "e7" / first["run_id"]
    clean_manifest(folder)
    # A root of its own, because two runs within a second would share a run ID.
    second = await play(resume=folder, root=tmp_path / "again")
    arms = {r["arm"]: r for r in second["metrics"]["arms"]}
    frontier = arms["always_frontier"]
    assert frontier["tasks"] == len(tasks)
    assert "stopped" not in frontier
    # Every task it finished but the last counts, and the lease saw only the ones played now.
    assert frontier["kept"]["tasks"] == stopped["tasks"] - 1
    raw = tmp_path / "again" / "e7" / second["run_id"] / "raw.jsonl"
    rows = [json.loads(line) for line in raw.open()]
    mine = [r for r in rows if r["arm"] == "always_frontier"]
    assert [r["task"] for r in mine] == [t.id for t in tasks]
    before = [r for r in mine if r.get("from_run") == first["run_id"]]
    assert len(before) == frontier["kept"]["tasks"]
    assert frontier["cost_usd"] == pytest.approx(sum(r["cost_usd"] for r in mine))
    assert frontier["lease"]["requests"] == sum(r["steps"] for r in mine if r not in before)
    assert sum(frontier["steps_by_model"].values()) == sum(r["steps"] for r in mine)
    assert any("counts" in n and first["run_id"] in n for n in second["notes"])
    assert frontier["paired"]["always_cheap"]["tasks"] == len(tasks)
    assert frontier["paired"]["always_cheap"]["this_cost_usd"] == pytest.approx(
        frontier["cost_usd"]
    )
    # Changing what an arm is makes its old tasks another arm's.
    with pytest.raises(ValueError, match="ran always_cheap with other settings"):
        await play(resume=folder, root=tmp_path / "again", cheap="fake/large")


async def test_a_run_over_two_tiers_says_what_each_cost_and_which_models_played_it(
    tmp_path: Path,
) -> None:
    config = fake_config(tmp_path, overrides={"policies": CASCADE})
    one, two = ([t for t in load_tasks() if t.level == level][:3] for level in (1, 2))
    summary = await run_e7(
        config,
        load_catalog(config.catalog),
        [*one, *two],
        root=tmp_path / "results",
        cascade="agent-cascade",
        order=["cascade", "fake/large"],
    )
    raw = tmp_path / "results" / "e7" / summary["run_id"] / "raw.jsonl"
    rows = [json.loads(line) for line in raw.open()]
    for arm in summary["metrics"]["arms"]:
        tiers = arm["by_level"]
        assert {level: found["tasks"] for level, found in tiers.items()} == {"1": 3, "2": 3}
        for level, found in tiers.items():
            mine = [r for r in rows if r["arm"] == arm["arm"] and r["level"] == int(level)]
            assert found["cost_usd"] == pytest.approx(sum(r["cost_usd"] for r in mine))
            assert sum(found["steps_by_model"].values()) == sum(r["steps"] for r in mine)
        assert sum(f["cost_usd"] for f in tiers.values()) == pytest.approx(arm["cost_usd"])
        assert arm["cost_usd"] > 0


async def test_a_run_that_is_killed_keeps_the_tasks_it_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: an arm's results reached the disk only when the whole arm was done, so a run
    # killed partway lost every task of that arm, though each had been paid for.
    config = fake_config(tmp_path)
    tasks = [t for t in load_tasks() if t.level == 1][:4]
    original = AgentLoop.run_task

    async def die_on_the_third(self: AgentLoop, task: Task, lease: str) -> TaskResult:
        if task.id == tasks[2].id:
            raise KeyboardInterrupt
        return await original(self, task, lease)

    monkeypatch.setattr(AgentLoop, "run_task", die_on_the_third)
    with pytest.raises(KeyboardInterrupt):
        await run_e7(
            config,
            load_catalog(config.catalog),
            tasks,
            root=tmp_path / "results",
            frontier="fake/large",
            order=["always_frontier"],
        )
    (folder,) = (tmp_path / "results" / "e7").iterdir()
    rows = [json.loads(line) for line in (folder / "raw.jsonl").open()]
    assert [r["task"] for r in rows] == [t.id for t in tasks[:2]]
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["status"] == "unfinished"
    assert "always_frontier" in manifest["settings"]["arms"]
    with pytest.raises(PublishRefused, match="lacks environment, finished_at"):
        publish(folder, tmp_path / "docs")


async def test_a_label_on_an_arm_alone_teaches_the_router_about_its_family(
    tmp_path: Path,
) -> None:
    # Three things each kept a label from teaching anything, with no error to say so. A pinned
    # request is stored with no family, an arm's own reference gave it families that no other
    # arm shares, and a session's first step was filed under another task than the rest.
    config = fake_config(tmp_path)
    summary = await run_e7(
        config,
        load_catalog(config.catalog),
        hard_tasks(2, 2001, 1),
        root=tmp_path / "results",
        cheap="fake/small",
        order=["fake/small", "fake/large", "always_cheap"],
    )
    rows = {r["arm"]: r for r in summary["metrics"]["arms"]}
    # The registry keeps the first version of a policy live, so a name that two models shared
    # would have had the second arm play the first one's model.
    assert set(rows["fake/small"]["steps_by_model"]) == {"fake/small"}
    assert set(rows["fake/large"]["steps_by_model"]) == {"fake/large"}
    assert [rows[a]["alone"] for a in rows] == ["fake/small", "fake/large", "fake/small"]
    path = sqlite_path(config.storage.db_url)
    assert path is not None
    with sqlite3.connect(path) as conn:
        stored = conn.execute(
            "SELECT session_id, id, task, prompt_family FROM requests ORDER BY id"
        ).fetchall()
    steps = {
        arm: [r[1:] for r in stored if r[0].startswith(f"{summary['run_id']}-{arm}:")]
        for arm in rows
    }
    assert all(len(steps[arm]) == sum(rows[arm]["steps_by_model"].values()) for arm in rows)
    assert {task for found in steps.values() for _, task, _ in found} == {"tool_step"}
    (family,) = {fam for arm in ("fake/small", "fake/large") for _, _, fam in steps[arm]}
    assert family is not None
    assert {fam for _, _, fam in steps["always_cheap"]} == {None}
    async with gateway_harness(tmp_path, config=config) as h:
        for arm in rows:
            for request_id, _, _ in steps[arm][:3]:
                body = {"request_id": request_id, "label": "reject", "source": "verifier"}
                sent = await h.client.post("/v1/feedback", json=body)
                assert sent.status_code == 200
        key = f"{family}/tool_step"
        # The pinned arm's labels say how the model does on the task and nothing of the family,
        # and the three steps of one session count once, because they share its outcome.
        assert h.gateway.label_stats.by_family == {
            (key, "fake/small"): (0.0, 1),
            (key, "fake/large"): (0.0, 1),
        }
        assert h.gateway.label_stats.by_task[("tool_step", "fake/small")] == (0.0, 2)


async def test_a_run_teaches_the_router_how_its_sessions_ended(tmp_path: Path) -> None:
    # A floor that the cheap model's catalog prior meets, and its record on this role does not.
    config = fake_config(tmp_path, overrides={"apps": {"eval": {"quality_floor": 0.3}}})
    catalog = load_catalog(config.catalog)
    first = await run_e7(
        config,
        catalog,
        hard_tasks(6, 2001, 1),
        root=tmp_path / "first",
        cheap="fake/small",
        order=["fake/small", "fake/large", "always_cheap", "economy"],
    )
    rows = {r["arm"]: r for r in first["metrics"]["arms"]}
    assert set(rows["economy"]["steps_by_model"]) == {"fake/small"}
    assert rows["fake/small"]["passed"] < 3 < rows["fake/large"]["passed"]
    folder = tmp_path / "first" / "e7" / first["run_id"]
    path = sqlite_path(config.storage.db_url)
    assert path is not None

    def labels() -> list[tuple[Any, ...]]:
        with sqlite3.connect(path) as conn:
            q = "SELECT label, source, reason, COUNT(*) FROM feedback GROUP BY 1, 2, 3 ORDER BY 1"
            return conn.execute(q).fetchall()

    with pytest.raises(ValueError, match="always_cheap was pinned to its model"):
        await teach(config, catalog, folder, ["fake/small", "always_cheap"])
    with pytest.raises(ValueError, match="has no session of cascade"):
        await teach(config, catalog, folder, ["cascade"])
    assert labels() == []
    taught = await teach(config, catalog, folder, ["fake/small", "fake/large"])
    assert [(t["sessions"], t["solved"], t["families"], t["models"]) for t in taught] == [
        (6, rows[model]["passed"], 1, [model]) for model in ("fake/small", "fake/large")
    ]
    stored = labels()
    assert [row[:3] for row in stored] == [
        ("accept", "verifier", "task_solved"),
        ("reject", "verifier", "task_failed"),
    ]
    assert sum(row[3] for row in stored) == sum(t["requests"] for t in taught)
    # On tasks it has never seen, the router now sends the role to the model that solves it, and
    # playing them teaches it nothing more.
    second = await run_e7(
        config, catalog, hard_tasks(3, 2101, 1), root=tmp_path / "second", order=["economy"]
    )
    assert set(second["metrics"]["arms"][0]["steps_by_model"]) == {"fake/large"}
    assert labels() == stored
    elsewhere = fake_config(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="names no ledger file"):
        await teach(elsewhere, catalog, folder, ["fake/small"])


def test_a_router_wins_only_when_it_is_as_good_and_a_quarter_cheaper() -> None:
    def alone_on(model: str) -> dict[str, Any]:
        return {"model": "switchyard/auto", "policy": f"alone-{model}", "alone": model}

    arms = {
        **{m: alone_on(m) for m in ("a/small", "b/mid", "c/top")},
        "economy": {"model": "switchyard/auto", "policy": "economy"},
        "balanced": {"model": "switchyard/auto", "policy": "balanced"},
    }

    def row(arm: str, passed: int, cost: float, tasks: int = 60) -> dict[str, Any]:
        return {"arm": arm, "passed": passed, "cost_usd": cost, "tasks": tasks}

    single = [row("a/small", 50, 0.2), row("b/mid", 58, 1.0), row("c/top", 60, 3.0)]
    routed = [row("economy", 57, 0.3), row("balanced", 58, 0.75)]
    found = verdict(arms, [*single, *routed], 60)
    assert found is not None
    # One model gets the same allowance as the router, so the middle one is the best here.
    assert (found["bar"], found["arm"], found["model"]) == (58, "b/mid", "b/mid")
    assert [(r["arm"], r["won"]) for r in found["routed"]] == [
        ("economy", False),
        ("balanced", True),
    ]
    assert found["routed"][1]["saved"] == pytest.approx(0.25)
    dearer = verdict(arms, [*single, row("balanced", 60, 0.76)], 60)
    assert dearer is not None
    assert dearer["routed"][0]["won"] is False
    # Nothing is said of a router that stopped early or that had fewer than two rivals.
    assert verdict(arms, [*single, row("balanced", 40, 0.1, tasks=41)], 60) is None
    assert verdict(arms, [single[1], *routed], 60) is None


def test_a_reference_is_an_arm_s_own_and_reads_as_nothing_else() -> None:
    found = {reference(f"20261223T100000Z-arm-{n}") for n in range(200)}
    assert len(found) == 200
    assert all(len(r) == 12 and r.isdigit() for r in found)
    assert not any(kinds_in(f"Reference {r}.") for r in found)


def test_an_arm_s_price_of_a_dollar_stays_where_its_policy_puts_it() -> None:
    # The eval app's budget is spent past its plan by any paid run, and pacing would answer by
    # raising lambda every minute until the default policy chose by cost alone.
    config = fake_config(Path("unused"))
    assert config.pacing.eta > 0
    assert _with_app(config, {}).pacing.eta == 0.0


async def test_an_arm_that_is_only_kept_plays_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("switchyard.bench.resume.loop_unchanged", lambda commit: True)
    config = fake_config(tmp_path)
    tasks = [t for t in load_tasks() if t.level == 1][:4]
    play = functools.partial(run_e7, config, load_catalog(config.catalog), frontier="fake/large")
    first = await play(tasks, root=tmp_path / "results", order=["always_frontier"])
    folder = tmp_path / "results" / "e7" / first["run_id"]
    clean_manifest(folder)
    raw = folder / "raw.jsonl"
    # The run stopped after three of its four tasks.
    raw.write_text("".join(raw.read_text().splitlines(keepends=True)[:3]))
    second = await play(
        tasks,
        root=tmp_path / "again",
        order=["always_frontier", "fake/small"],
        resume=folder,
        keep=["always_frontier"],
    )
    kept, small = second["metrics"]["arms"]
    assert (kept["tasks"], kept["lease"]) == (3, {})
    assert kept["kept"] == {
        "tasks": 3,
        "only": True,
        "runs": {first["run_id"]: {"commit": "0123456", "tasks": 3}},
    }
    assert small["tasks"] == 4
    # What the kept model would have done on the last task is not known, so it cannot be the
    # one to beat, whatever it solved of the others.
    assert second["metrics"].get("to_beat", {}).get("arm") != "always_frontier"
    with pytest.raises(ValueError, match="only from a run that this one resumes"):
        await play(tasks, order=["always_frontier"], keep=["always_frontier"])
    with pytest.raises(ValueError, match="no arm balanced to keep"):
        await play(tasks, order=["always_frontier"], keep=["balanced"], resume=folder)


def test_the_model_to_beat_is_the_cheapest_that_solved_nearly_every_task() -> None:
    arms = {
        "always_cheap": {"model": "a/cheap", "policy": None},
        "always_frontier": {"model": "a/dear", "policy": None},
        "b/mid": {"model": "switchyard/auto", "policy": "alone-b/mid", "alone": "b/mid"},
        "cascade": {"model": "switchyard/auto", "policy": "agent-cascade"},
    }

    def row(arm: str, passed: int, cost: float, tasks: int = 40) -> dict[str, Any]:
        return {"arm": arm, "passed": passed, "cost_usd": cost, "tasks": tasks}

    # The cascade is cheaper and solved them all, but it is no single model.
    routed = row("cascade", 40, 1.0)
    rows = [row("always_cheap", 37, 0.2), row("always_frontier", 40, 9.0), routed]
    assert to_beat(arms, rows, 40) == {"arm": "always_frontier", "model": "a/dear", "bar": 38}
    rows.append(row("b/mid", 38, 2.0))
    assert to_beat(arms, rows, 40) == {"arm": "b/mid", "model": "b/mid", "bar": 38}
    # One that stopped early cannot be it, and with no other there is nothing to beat.
    assert to_beat(arms, [row("b/mid", 21, 1.0, tasks=21), routed], 40) is None


def test_two_arms_are_compared_only_on_the_tasks_both_played() -> None:
    def played(*outcomes: bool, cost: float) -> list[dict[str, Any]]:
        return [
            {"task": f"t{k}", "passed": won, "cost_usd": cost} for k, won in enumerate(outcomes)
        ]

    found = paired(
        {
            "escalation": played(True, True, False, True, cost=0.2),
            "always_cheap": played(True, False, False, False, cost=0.01),
            "always_frontier": played(True, True, cost=0.3),
            "balanced": [],
        }
    )
    frontier = found["escalation"]["always_frontier"]
    assert (frontier["tasks"], frontier["this_passed"], frontier["other_passed"]) == (2, 2, 2)
    assert frontier["this_cost_usd"] == pytest.approx(0.4)
    assert frontier["other_cost_usd"] == pytest.approx(0.6)
    cheap = found["escalation"]["always_cheap"]
    assert (cheap["tasks"], cheap["this_only"], cheap["other_only"]) == (4, 2, 0)
    # An arm that never ran has nothing to compare, which is no evidence that two are equal.
    assert "balanced" not in found
    results = {"cascade": played(True, True, cost=0.1), "b/mid": played(True, False, cost=0.05)}
    beside = paired(results, ["always_cheap", "b/mid"])
    assert (beside["cascade"]["b/mid"]["this_only"], "b/mid" in beside) == (1, False)
