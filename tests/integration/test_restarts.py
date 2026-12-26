"""What the gateway keeps between restarts (design sections 9.3, 9.5, 9.6, 12.10 and 13.6).

Sessions, compaction checkpoints, cached answers, admin logins and the daily
counters used to live only in memory, so every restart lost them. Each test
here runs one gateway, stops it, and starts another on the same database.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import insert, select

from support.gateway import GatewayHarness, gateway_harness
from switchyard.cache.responses import SemanticEntry
from switchyard.context.fitter import Checkpoint
from switchyard.context.sessions import Draw, Session
from switchyard.core.clock import ManualClock
from switchyard.core.types import CanonicalResponse, Message, TextPart, Usage
from switchyard.telemetry.ledger.schema import (
    cache_entries,
    gateway_state,
    sessions,
    ui_sessions,
)

APPS = {
    "apps": {
        "default": {},
        "eval": {"cache": {"exact": False, "semantic": False}},
        "quiet": {"store_content": "redacted"},
    }
}


def ask(text: str, **kw: Any) -> dict[str, Any]:
    return {
        "model": "fake/small",
        "messages": [{"role": "user", "content": text}],
        "temperature": 0,
        **kw,
    }


async def rows(h: GatewayHarness, table: Any) -> list[dict[str, Any]]:
    async with h.gateway.db.connect() as conn:
        return [dict(r) for r in (await conn.execute(select(table))).mappings().all()]


def answer(text: str) -> CanonicalResponse:
    return CanonicalResponse(
        id="resp",
        model="fake/small",
        backend_id="fake-local",
        message=Message(role="assistant", parts=[TextPart(text=text)]),
        finish_reason="stop",
        usage=Usage(input_tokens=5, output_tokens=2),
    )


async def test_sessions_and_cached_answers_outlive_a_restart(tmp_path: Path) -> None:
    # Regression: sessions and cached answers lived only in memory, so after a restart
    # every repeated question was paid for again and no model's prompt cache was known.
    question = ask("What is two plus two?", switchyard={"session_id": "s-1"})
    async with gateway_harness(tmp_path, overrides=APPS) as h:
        first = await h.client.post("/v1/chat/completions", json=question)
        assert first.headers["x-switchyard-cache"] == "miss"
        quiet = await h.client.post(
            "/v1/chat/completions", json=question, headers={"x-switchyard-app": "quiet"}
        )
        assert quiet.status_code == 200, quiet.text
        model = first.headers["x-switchyard-model"]
    async with gateway_harness(tmp_path, overrides=APPS) as h:
        again = await h.client.post("/v1/chat/completions", json=question)
        assert again.status_code == 200, again.text
        assert again.headers["x-switchyard-cache"] == "exact"
        assert again.json()["choices"][0]["message"] == first.json()["choices"][0]["message"]
        (session,) = [s for s in h.gateway.sessions.named("s-1") if s.app == "default"]
        assert (session.turns, session.current_model) == (1, model)
        assert model in session.models
        # The app that stores redacted content kept its session but not its answer.
        kept = await rows(h, cache_entries)
        assert {r["app"] for r in kept} == {"default"}
        assert {r["app"] for r in await rows(h, sessions)} == {"default", "quiet"}
        quiet_again = await h.client.post(
            "/v1/chat/completions", json=question, headers={"x-switchyard-app": "quiet"}
        )
        assert quiet_again.headers["x-switchyard-cache"] == "miss"


async def test_checkpoints_semantic_entries_and_daily_counters_come_back(tmp_path: Path) -> None:
    today = date(2026, 1, 1)
    vector = np.ones(4, dtype=np.float32) / 2.0
    async with gateway_harness(tmp_path, overrides=APPS, clock=ManualClock()) as h:
        gw = h.gateway
        now = gw.clock.monotonic()
        gw.sessions.restore(
            Session(
                key="s:default:s-2:",
                app="default",
                created=now,
                last_seen=now,
                draw=Draw(0.05, ("fake/small", "fake/large"), "fake/small"),
            )
        )
        gw.sessions.restore(Session(key="s:quiet:s-3:", app="quiet", created=now, last_seen=now))
        gw.sessions.changed("s:default:s-2:")
        for key in ("s:default:s-2:", "s:quiet:s-3:"):
            gw.compactions.add(key, Checkpoint(1, 5, "they agreed on Tuesday", "h1"))
        entry = SemanticEntry("r-1", "Who wrote it?", vector, answer("Ann did."), now)
        gw.semantic_cache.put("scope-1", entry, app="default")
        # What an older version saved under a name that is gone does no harm.
        spent = {"name": "exploration", "value_json": "{}", "updated_at": "2026-01-01T00:00:00Z"}
        async with gw.db.begin() as conn:
            await conn.execute(insert(gateway_state), spent)
        gw.audit_budget.day, gw.audit_budget.spent_nusd = today, 7_000
        gw.hit_model.observe("anthropic", 30.0, 100, 80)
    # The next run starts after a reboot, on a monotonic clock that began again near zero.
    later = ManualClock(wall=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=60), mono=5.0)
    async with gateway_harness(tmp_path, overrides=APPS, clock=later) as h:
        gw = h.gateway
        assert [c.summary for c in gw.compactions.checkpoints("s:default:s-2:")] == [
            "they agreed on Tuesday"
        ]
        # A summary is content, so the app that stores redacted content kept none on disk.
        assert gw.compactions.checkpoints("s:quiet:s-3:") == []
        restored = gw.sessions.peek("s:default:s-2:")
        assert restored is not None
        assert abs((later.monotonic() - restored.last_seen) - 60.0) < 0.01
        # A session that tries a model goes on with it, so a restart cannot split its outcome.
        assert restored.draw == Draw(0.05, ("fake/small", "fake/large"), "fake/small")
        hit = gw.semantic_cache.lookup("scope-1", "Who wrote it?", vector, later.monotonic())
        assert hit is not None
        assert hit.entry.response.message.text() == "Ann did."
        assert (gw.audit_budget.day, gw.audit_budget.spent_nusd) == (today, 7_000)
        assert gw.hit_model.seen == {("anthropic", 0): (0.8, 1)}


async def test_what_has_outlived_its_lifetime_stays_behind(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, overrides=APPS, clock=ManualClock()) as h:
        await h.client.post("/v1/chat/completions", json=ask("Name a colour."))
        await h.client.post(
            "/v1/chat/completions",
            json=ask("Name a fruit.", switchyard={"session_id": "s-4"}),
        )
    # Two hours on, the derived session has expired, the named one has not, and the
    # cached answers, which live a day, still serve.
    later = ManualClock(wall=datetime(2026, 1, 1, 2, tzinfo=UTC), mono=50.0)
    async with gateway_harness(tmp_path, overrides=APPS, clock=later) as h:
        keys = [s.key for s in h.gateway.sessions._sessions.values()]  # pyright: ignore[reportPrivateUsage]
        assert [k.split(":")[0] for k in keys] == ["s"]
        again = await h.client.post("/v1/chat/completions", json=ask("Name a colour."))
        assert again.headers["x-switchyard-cache"] == "exact"
    a_day_on = ManualClock(wall=datetime(2026, 1, 2, 3, tzinfo=UTC), mono=50.0)
    async with gateway_harness(tmp_path, overrides=APPS, clock=a_day_on) as h:
        assert len(h.gateway.sessions) == 0
        stale = await h.client.post("/v1/chat/completions", json=ask("Name a colour."))
        assert stale.headers["x-switchyard-cache"] == "miss"
        # The save at the end of the last run dropped what had expired.
    async with gateway_harness(tmp_path, overrides=APPS, clock=a_day_on) as h:
        assert {r["created_at"][:10] for r in await rows(h, cache_entries)} == {"2026-01-02"}


async def test_an_admin_login_outlives_a_restart_but_not_its_key(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, auth="keys") as h:
        form = await h.client.get("/ui/login")
        token = form.text.split('name="csrf" value="')[1].split('"')[0]
        done = await h.client.post("/ui/login", data={"key": h.key, "csrf": token})
        assert done.status_code == 303
        cookie = h.client.cookies.get("sy_session")
        assert cookie
        stored = await rows(h, ui_sessions)
        # The store keeps a hash of the token, never the token itself.
        assert len(stored) == 1
        assert cookie not in str(stored)
        key_id = stored[0]["key_id"]
    async with gateway_harness(tmp_path, auth="keys") as h:
        h.client.cookies.set("sy_session", cookie, path="/ui")
        home = await h.client.get("/ui/")
        assert home.status_code == 200, home.headers.get("location")
        assert h.keys is not None
        await h.keys.revoke(key_id)
        away = await h.client.get("/ui/")
        assert away.status_code == 303
