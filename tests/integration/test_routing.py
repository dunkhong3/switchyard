"""Routing end to end, from virtual models and aliases to traces, dry runs and `switchyard explain` (M5)."""

from __future__ import annotations

import asyncio
import gc
import json
import random
import statistics
from pathlib import Path
from typing import Any

from sqlalchemy import select, text

from support.gateway import FAST_PROFILE, gateway_harness
from support.sessions import FINE, Session
from switchyard.cli.explain_cmd import load_rows
from switchyard.context.sessions import Draw
from switchyard.core.clock import ManualClock
from switchyard.core.config import PolicyConfig
from switchyard.routing.trace import render_explain
from switchyard.telemetry.ledger.schema import decisions, requests

USER = [{"role": "user", "content": "What is the capital of France?"}]


def chat(model: str = "switchyard/auto", **kw: Any) -> dict[str, Any]:
    return {"model": model, "messages": kw.pop("messages", USER), **kw}


async def rows(h: Any, table: Any) -> list[dict[str, Any]]:
    await h.gateway.ledger.flush()
    async with h.gateway.db.connect() as conn:
        return [dict(r) for r in (await conn.execute(select(table))).mappings().all()]


async def test_auto_routes_and_explains_itself_in_headers_and_the_ledger(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        resp = await h.client.post("/v1/chat/completions", json=chat())
        assert resp.status_code == 200, resp.text
        # Neither fake has labels of its own, so none has proved that it meets the 0.85
        # floor, and the cheapest that is likely to serves and says so.
        assert resp.headers["x-switchyard-model"] == "fake/large"
        assert resp.headers["x-switchyard-policy"].startswith("economy@")
        assert resp.headers["x-switchyard-router"] == "prior@catalog"
        assert resp.headers["x-switchyard-degraded"] == "floor_unproved"
        (decision,) = await rows(h, decisions)
        trace = json.loads(decision["trace_json"])
        assert decision["chosen_model"] == "fake/large"
        assert decision["plan_type"] == "single"
        assert decision["snapshot_hash"]
        assert trace["plan"]["fallbacks"] == ["fake/small"]
        (row,) = await rows(h, requests)
        assert row["task"] == "qa"
        assert row["prompt_family"] == trace["features"]["prompt_family"]
        assert row["policy_name"] == "economy"
        assert row["router_version"] == "prior@catalog"


async def test_an_app_names_the_role_of_its_prompts(tmp_path: Path) -> None:
    """Prompts that differ in a customer's name are of one role when the app says so (ADR 0056)."""

    def to(customer: str, **kw: Any) -> dict[str, Any]:
        return chat(messages=[{"role": "system", "content": f"You help {customer}."}, *USER], **kw)

    async with gateway_harness(tmp_path) as h:
        for body, headers in (
            (to("Anna"), {"x-switchyard-role": "planner"}),
            (to("Ben", switchyard={"role": "planner"}), {}),
            # What the body says goes before the header.
            (to("Chloe", switchyard={"role": "planner"}), {"x-switchyard-role": "critic"}),
            (to("Dora"), {}),
        ):
            resp = await h.client.post("/v1/chat/completions", json=body, headers=headers)
            assert resp.status_code == 200, resp.text
        *named, unnamed = [r["prompt_family"] for r in await rows(h, requests)]
        assert named == ["planner"] * 3
        assert len(unnamed) == 12
        long = await h.client.post(
            "/v1/chat/completions", json=chat(), headers={"x-switchyard-role": "x" * 101}
        )
        assert long.status_code == 400
        assert long.json()["error"]["param"] == "x-switchyard-role"


TERRA, SONNET = "openai/gpt-6.1-terra", "anthropic/claude-sonnet-5-5"
LUNA, SOL = "openai/gpt-6-luna", "openai/gpt-6.2-sol"
# The catalog's own models, with its guesses and its prices, all of them answered by the fakes.
PRICED = {
    "models": [
        {"id": m, "provider": "fake-api", "upstream": "fake/large"}
        for m in (LUNA, TERRA, SONNET, SOL)
    ],
    "apps": {
        # Labels are not kept by app, so an app with one model gathers what the others know of it.
        "luna": {"allowed_models": [LUNA]},
        "terra": {"allowed_models": [TERRA]},
        "claude": {"allowed_models": ["anthropic/*"]},
        "dearer": {"reference_model": SONNET},
        "strict": {"floor_strict": True},
    },
}


async def _session(h: Any, name: str, app: str = "default") -> Any:
    """The first request of a session, which the router sends where the app's role goes."""
    return await h.client.post(
        "/v1/chat/completions",
        json=chat(),
        headers={
            "x-switchyard-app": app,
            "x-switchyard-session": name,
            "x-switchyard-task": "qa",
        },
    )


async def _ended(h: Any, name: str, app: str, *, solved: bool) -> Any:
    """A session of one request, and how the app says it ended."""
    sent = await _session(h, name, app)
    assert sent.status_code == 200, sent.text
    body = {
        "request_id": sent.headers["x-switchyard-request-id"],
        "label": "accept" if solved else "reject",
    }
    await h.gateway.ledger.flush()
    assert (await h.client.post("/v1/feedback", json=body)).status_code == 200
    return sent


async def test_a_cheaper_model_that_comes_late_is_not_kept_out_by_a_proved_one(
    tmp_path: Path,
) -> None:
    """Regression test for v1.2.0, under which an install that had proved Claude Sonnet 5.5 with
    an Anthropic key alone stayed on it at about four times the price once it had GPT-6.1 Terra."""
    async with gateway_harness(tmp_path, overrides=PRICED) as h:
        for i in range(12):
            sent = await _ended(h, f"early-{i}", "claude", solved=True)
            assert sent.headers["x-switchyard-model"] == SONNET
        # The last of those had proved the model, so its answers carried no warning any more.
        assert "x-switchyard-degraded" not in sent.headers
        late = await _session(h, "late")
        assert late.headers["x-switchyard-model"] == TERRA
        assert late.headers["x-switchyard-degraded"] == "floor_unproved"


async def test_a_role_that_no_model_does_well_stays_with_the_cheapest_that_do_it_as_well(
    tmp_path: Path,
) -> None:
    """Regression test for v1.2.0, under which a role that Terra solved three times in four went on
    to Claude Sonnet 5.5, GPT-6.2 Sol and whatever dearer guess the catalog had next."""
    async with gateway_harness(tmp_path, overrides=PRICED) as h:
        for i in range(24):
            for app in ("luna", "terra"):
                await _ended(h, f"{app}-{i}", app, solved=i % 4 > 0)
        settled = await _session(h, "next")
        assert settled.headers["x-switchyard-model"] == LUNA
        # The header still says that the app's own floor is not met, and a strict one refuses.
        assert settled.headers["x-switchyard-degraded"] == "floor_unmet"
        strict = await _session(h, "strict", "strict")
        assert (strict.status_code, strict.json()["error"]["code"]) == (422, "quality_floor_unmet")
        # An app that would pay for a better model names one, and the router goes up to its price.
        dearer = await _session(h, "dearer", "dearer")
        assert dearer.headers["x-switchyard-model"] in (SONNET, SOL)
        assert dearer.headers["x-switchyard-degraded"] == "floor_unproved"
        await h.gateway.ledger.flush()
        db_url = f"sqlite+aiosqlite:///{tmp_path}/switchyard.db"
        row, trace, tries = await load_rows(db_url, settled.headers["x-switchyard-request-id"])
        assert row is not None
        assert trace is not None
        shown = render_explain(row, trace, tries)
        assert f"The app's reference model {TERRA} misses it by its own labels" in shown


async def test_economy_with_a_low_floor_takes_the_free_local_model(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        body = chat("switchyard/economy", switchyard={"quality_floor": 0.3})
        resp = await h.client.post("/v1/chat/completions", json=body)
        assert resp.headers["x-switchyard-model"] == "fake/small"
        assert resp.headers["x-switchyard-policy"].startswith("economy@")


async def test_private_stays_on_local_backends(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        resp = await h.client.post("/v1/chat/completions", json=chat("switchyard/private"))
        assert resp.headers["x-switchyard-provider"] == "fake-local"
        (decision,) = await rows(h, decisions)
        trace = json.loads(decision["trace_json"])
        assert {"model": "fake/large", "eliminated": "privacy"}.items() <= next(
            c for c in trace["candidates"] if c["model"] == "fake/large"
        ).items()
        assert trace["features"]["sensitivity"] == "private"


async def test_a_pinned_request_goes_only_where_its_sensitivity_permits(tmp_path: Path) -> None:
    """A pinned request skips the router, so its backends are checked for privacy on their own."""
    apps = {"secret": {"sensitivity": "private"}, "narrow": {"allowed_providers": ["fake-local"]}}
    async with gateway_harness(tmp_path, overrides={"apps": apps}) as h:

        async def send(model: str, app: str = "default", **controls: Any) -> Any:
            body = chat(model, switchyard=controls)
            return await h.client.post(
                "/v1/chat/completions", json=body, headers={"x-switchyard-app": app}
            )

        refused = await send("fake/large", sensitivity="private")
        assert refused.status_code == 403, refused.text
        assert refused.json()["error"]["code"] == "model_not_allowed"
        assert "private" in refused.json()["error"]["message"]
        assert (await send("fake/small", sensitivity="private")).status_code == 200
        # A private app keeps every pinned request local, and a request cannot lower that.
        assert (await send("fake/large", "secret")).status_code == 403
        assert (await send("fake/large", "secret", sensitivity="public")).status_code == 403
        # Internal data goes only to local backends and the providers its app allows.
        assert (await send("fake/large", "narrow")).status_code == 403
        assert (await send("fake/large")).status_code == 200


async def test_include_trace_adds_the_switchyard_object_in_both_formats(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        resp = await h.client.post(
            "/v1/chat/completions", json=chat(switchyard={"include_trace": True})
        )
        extra = resp.json()["switchyard"]
        assert extra["request_id"] == resp.headers["x-switchyard-request-id"]
        assert extra["decision"]["plan"]["model"] == "fake/large"
        assert extra["cost_usd"] == resp.headers["x-switchyard-cost-usd"]
        assert extra["attempts"][0]["model"] == "fake/large"
        message = {
            "model": "switchyard/auto",
            "max_tokens": 64,
            "messages": USER,
            "switchyard": {"include_trace": True},
        }
        anth = await h.client.post("/v1/messages", json=message)
        assert anth.status_code == 200, anth.text
        assert anth.json()["switchyard"]["decision"]["policy"]["name"] == "economy"
        plain = await h.client.post("/v1/chat/completions", json=chat())
        assert "switchyard" not in plain.json()


async def test_dry_run_decides_without_calling_a_model(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        resp = await h.client.post(
            "/v1/chat/completions", json=chat(), headers={"x-switchyard-dry-run": "true"}
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["object"] == "switchyard.decision"
        assert body["switchyard"]["decision"]["plan"]["model"] == "fake/large"
        assert body["switchyard"]["targets"][0] == {"model": "fake/large", "provider": "fake-api"}
        (row,) = await rows(h, requests)
        assert row["status"] == "dry_run"
        assert row["final_model"] is None
        assert len(await rows(h, decisions)) == 1


async def test_aliases_route_with_the_named_model_as_reference(tmp_path: Path) -> None:
    overrides = {
        "apps": {
            "default": {
                "aliases": {
                    "claude-sonnet-5-5": {
                        "target": "switchyard/auto",
                        "reference_model": "fake/large",
                    },
                    "small": {"target": "fake/small"},
                }
            }
        }
    }
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        resp = await h.client.post("/v1/chat/completions", json=chat("claude-sonnet-5-5"))
        assert resp.status_code == 200, resp.text
        (decision,) = await rows(h, decisions)
        floor = json.loads(decision["trace_json"])["floor"]
        assert floor["source"] == "reference"
        assert floor["reference_model"] == "fake/large"
        assert floor["value"] == 0.83
        renamed = await h.client.post("/v1/chat/completions", json=chat("small"))
        assert renamed.status_code == 200, renamed.text
        assert renamed.headers["x-switchyard-model"] == "fake/small"
        assert renamed.headers["x-switchyard-policy"] == "pinned"


async def test_bad_controls_are_refused(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        policy = await h.client.post(
            "/v1/chat/completions", json=chat(switchyard={"policy": "nope"})
        )
        assert policy.status_code == 400
        task = await h.client.post("/v1/chat/completions", json=chat(switchyard={"task": "poetry"}))
        assert task.status_code == 400


async def test_no_feasible_model_is_a_422_with_a_stored_trace(tmp_path: Path) -> None:
    overrides = {"apps": {"default": {"allowed_models": ["fake/nothing"]}}}
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        resp = await h.client.post("/v1/chat/completions", json=chat())
        assert resp.status_code == 422
        body = resp.json()
        assert body["error"]["code"] == "no_feasible_model"
        assert "trace" not in body["switchyard"]
        assert body["switchyard"]["eliminated"] == {
            "fake/small": "not_allowed",
            "fake/large": "not_allowed",
        }
        (decision,) = await rows(h, decisions)
        assert decision["chosen_model"] is None


async def test_pinned_requests_get_a_short_trace(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        resp = await h.client.post("/v1/chat/completions", json=chat("fake/small"))
        assert resp.headers["x-switchyard-policy"] == "pinned"
        assert "x-switchyard-router" not in resp.headers
        (decision,) = await rows(h, decisions)
        assert json.loads(decision["trace_json"])["reasons"] == ["pinned"]


async def test_explain_reads_the_ledger(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        resp = await h.client.post("/v1/chat/completions", json=chat())
        rid = resp.headers["x-switchyard-request-id"]
        await h.gateway.ledger.flush()
        req, trace, tries = await load_rows(h.gateway.config.storage.db_url, rid)
        assert req is not None
        assert trace is not None
        text = render_explain(req, trace, tries)
        assert f"Request {rid} from app default asked for switchyard/auto." in text
        assert "chose fake/large" in text
        assert "fake-api" in text
        missing = await load_rows(h.gateway.config.storage.db_url, "nope")
        assert missing == (None, None, [])


async def test_decision_time_p99_at_64_concurrent_requests(tmp_path: Path) -> None:
    """The M5 latency target with the gateway under load, embedding excluded.

    It checks each decision's own CPU time, because a shared CI runner stretched the wall clock
    until the p99 passed 30 ms twice, while this laptop never saw a decision above 0.6 ms, and
    the wall-clock latency of the whole gateway is what benchmark E1 measures. Run after a
    thousand other tests in one process, one decision once took 11 ms of CPU, which a run on
    its own never came near, so a first round that warms the caches is not counted, the heap
    that earlier tests left behind is frozen out of the garbage collector's way, and 640
    decisions rather than 192 keep a single outlier from deciding the p99.
    """
    # A load test repeats itself on purpose, so the loop guard and the client limits are off,
    # and so is shedding load when the event loop lags, which on a slow CI runner turned one
    # request away with a 503, as they all are for the gateway benchmark (ADR 0013).
    unlimited = {"loop_guard": False, "limits": {"rpm": None, "tpm": None, "concurrent": None}}
    admission = {"global_max_inflight": 100_000, "shed_loop_lag_ms": 60_000}
    overrides = {"apps": {"default": unlimited}, "reliability": {"admission": admission}}
    async with gateway_harness(tmp_path, overrides=overrides) as h:

        async def burst(round_: int) -> list[str]:
            replies = await asyncio.gather(
                *(
                    h.client.post(
                        "/v1/chat/completions",
                        json=chat(messages=[{"role": "user", "content": f"Question {round_}-{i}"}]),
                    )
                    for i in range(64)
                )
            )
            refused = [(r.status_code, r.text[:300]) for r in replies if r.status_code != 200]
            assert not refused, refused[:3]
            return [r.headers["x-switchyard-request-id"] for r in replies]

        await burst(0)
        gc.collect()
        gc.freeze()
        measured: set[str] = set()
        try:
            for round_ in range(1, 11):
                measured.update(await burst(round_))
        finally:
            gc.unfreeze()
        times = [
            json.loads(d["trace_json"])["decided_cpu_us"]
            for d in await rows(h, decisions)
            if d["request_id"] in measured
        ]
        assert len(times) == 640
        p99 = statistics.quantiles(times, n=100)[98]
        assert p99 <= 10_000, f"p99 decision CPU time {p99} us"


EXPLORING = {
    "explore": True,
    "cache": {"exact": False, "semantic": False},
    "loop_guard": False,
    "limits": {"rpm": None, "tpm": None, "concurrent": None},
}


async def test_only_an_app_that_opts_in_explores_and_never_with_private_data_or_a_strict_floor(
    tmp_path: Path,
) -> None:
    # Both models have a local backend that costs what its power does, so that the private app
    # has a cheaper model to try as well, and the strict floor is one that a guess can meet.
    weak = {"mode": "owned", "active_watts": 100, "usd_per_kwh": 0.30}
    fake = {"kind": "fake", "profile_file": str(FAST_PROFILE)}
    overrides = {
        "providers": [
            {**fake, "id": "one", "local": True, "payment": weak},
            {**fake, "id": "two", "local": True, "payment": {**weak, "active_watts": 900}},
        ],
        "models": [
            {"id": "fake/small", "provider": "one"},
            {"id": "fake/large", "provider": "two"},
        ],
        "apps": {
            "default": EXPLORING,
            "quiet": {**EXPLORING, "explore": False},
            "secret": {**EXPLORING, "sensitivity": "private"},
            "strict": {**EXPLORING, "floor_strict": True, "quality_floor": 0.5},
        },
    }
    async with gateway_harness(tmp_path, overrides=overrides, clock=ManualClock()) as h:
        h.gateway.ids.rng = random.Random(3)
        for app in ("default", "quiet", "secret", "strict"):
            for i in range(80):
                body = {
                    "model": "switchyard/auto",
                    "messages": [{"role": "user", "content": f"Summarize item {i}."}],
                    "max_tokens": 10,
                }
                r = await h.client.post(
                    "/v1/chat/completions", json=body, headers={"x-switchyard-app": app}
                )
                assert r.status_code == 200, r.text
        await h.gateway.ledger.flush()
        async with h.gateway.db.connect() as conn:
            found = (
                await conn.execute(
                    text(
                        "SELECT r.app, d.chosen_model, d.explored, d.propensity FROM decisions d "
                        "JOIN requests r ON r.id = d.request_id"
                    )
                )
            ).fetchall()
    seen = {app: {(m, e, p) for a, m, e, p in found if a == app} for app in overrides["apps"]}
    assert seen["default"] == {("fake/large", 0, 0.9), ("fake/small", 1, 0.1)}
    for app in ("quiet", "secret", "strict"):
        assert seen[app] == {("fake/large", 0, 1.0)}


async def test_a_session_that_explores_is_served_by_one_model_to_its_end(tmp_path: Path) -> None:
    """Regression test, since exploration was drawn for every request, so about one in five of
    these sessions was served by two models, and its outcome taught the router about both."""
    clock = ManualClock()
    async with gateway_harness(
        tmp_path, overrides={"apps": {"default": EXPLORING}}, clock=clock
    ) as h:
        h.gateway.ids.rng = random.Random(3)
        for n in range(60):
            session = Session(h.client, f"agent-{n}")
            for _ in range(10):
                await session.send()
                session.tool_step(FINE)
        await h.gateway.ledger.flush()
        async with h.gateway.db.connect() as conn:
            found = (
                await conn.execute(
                    text(
                        "SELECT r.session_id, COUNT(*), COUNT(DISTINCT r.final_model), "
                        "COUNT(DISTINCT d.propensity), SUM(d.explored) FROM decisions d "
                        "JOIN requests r ON r.id = d.request_id GROUP BY r.session_id"
                    )
                )
            ).fetchall()
    assert len(found) == 60
    assert {(steps, models, chances) for _, steps, models, chances, _ in found} == {(10, 1, 1)}
    explored = [e for *_, e in found]
    assert set(explored) == {0, 10}


async def test_a_shadow_policy_does_not_follow_the_session_s_draw(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, overrides={"apps": {"default": EXPLORING}}) as h:
        now = h.gateway.clock.monotonic()
        registry = h.gateway.governance.registry
        version = registry.register(
            "economy", PolicyConfig(type="quality").model_dump(by_alias=True, mode="json"), "test"
        )
        registry.shadow("economy", version.version, "test")
        h.gateway.governance.refresh()
        session = h.gateway.sessions.get("s:default:agent:", "default", now, explicit=True)
        session.draw = Draw(0.05, ("fake/small",), "fake/small")
        sent = await Session(h.client, "agent").send()
        assert sent.headers["x-switchyard-model"] == "fake/small"
        await h.gateway.ledger.flush()
        async with h.gateway.db.connect() as conn:
            shadow = (
                await conn.execute(text("SELECT chosen_model, agrees FROM shadow_decisions"))
            ).one()
    assert tuple(shadow) == ("fake/large", 0)
