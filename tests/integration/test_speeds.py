"""The gateway learns a hosted model's speed from its own ledger, now and after a restart (M37)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from support.gateway import GatewayHarness, gateway_harness
from switchyard.core.config import AppConfig
from switchyard.execution.attempts import _hedge_after_s
from switchyard.execution.speeds import LEAST, WINDOW
from switchyard.routing.latency import Speed

HOSTED, LOCAL = ("fake-api", "fake/large"), ("fake-local", "fake/small")
UNLIMITED = {
    "loop_guard": False,
    "cache": {"exact": False, "semantic": False},
    "limits": {"rpm": None, "tpm": None, "concurrent": None},
}


async def ask(h: GatewayHarness, model: str, times: int, **more: Any) -> None:
    for n in range(times):
        body = {
            "model": model,
            "messages": [{"role": "user", "content": f"Tell me {n + 1} things about trains."}],
            **more,
        }
        reply = await h.client.post("/v1/chat/completions", json=body)
        assert reply.status_code == 200, reply.text


def sql(tmp_path: Path, statement: str) -> list[Any]:
    conn = sqlite3.connect(tmp_path / "switchyard.db")
    try:
        with conn:
            done = conn.execute(statement)
            assert done.rowcount != 0, statement
            return done.fetchall()
    finally:
        conn.close()


async def test_the_router_sees_a_hosted_models_own_speed_once_it_has_enough_answers(
    tmp_path: Path,
) -> None:
    async with gateway_harness(tmp_path, overrides={"apps": {"default": UNLIMITED}}) as h:
        await ask(h, "fake/large", LEAST - 1)
        await ask(h, "fake/small", LEAST)
        assert h.gateway.speeds.get(*HOSTED) is None
        await ask(h, "fake/large", 1, stream=True)
        learned = h.gateway.speeds.get(*HOSTED)
        # The fast fake takes a few milliseconds, where the catalog says 400 to the first token.
        assert learned is not None
        assert learned.ttft_ms < 200
        # A backend of our own has its fitted model and its queue, so its answers are not counted.
        assert h.gateway.speeds.get(*LOCAL) is None
        await ask(h, "switchyard/auto", 1)
        await h.gateway.ledger.flush()
    [(trace,)] = sql(
        tmp_path,
        "SELECT d.trace_json FROM decisions d JOIN requests r ON r.id = d.request_id "
        "WHERE r.requested_model = 'switchyard/auto'",
    )
    seen = json.loads(trace)["snapshot"]["backends"]["|".join(HOSTED)]
    assert (seen["ttft_ms"], seen["output_tps"]) == (learned.ttft_ms, learned.output_tps)
    # The next gateway starts from the same calls. The ledger keeps whole milliseconds, which the
    # fast fake needs none of, so its calls are given a second each here.
    sql(tmp_path, "UPDATE attempts SET total_ms = 1000 + output_tokens, ttft_ms = NULL")
    async with gateway_harness(tmp_path) as again:
        after = again.gateway.speeds.get(*HOSTED)
        assert after is not None
        assert after.ttft_ms + 100 * 1000 / after.output_tps == pytest.approx(1100, rel=0.1)
        assert LOCAL not in again.gateway.speeds.recent


async def test_a_starting_gateway_reads_only_the_last_calls_that_finished_and_were_counted(
    tmp_path: Path,
) -> None:
    async with gateway_harness(tmp_path, overrides={"apps": {"default": UNLIMITED}}) as h:
        await ask(h, "fake/large", WINDOW + 6)
    ids = "SELECT request_id FROM attempts ORDER BY request_id"
    # The oldest three calls took a minute each, and there are enough newer ones to leave them out.
    # The newest broke off, and the one before it had its tokens guessed.
    sql(tmp_path, "UPDATE attempts SET total_ms = 900")
    sql(tmp_path, f"UPDATE attempts SET total_ms = 60000 WHERE request_id IN ({ids} LIMIT 3)")
    sql(
        tmp_path,
        "UPDATE attempts SET total_ms = 30000, status = 'error' "
        f"WHERE request_id IN ({ids} DESC LIMIT 1)",
    )
    sql(
        tmp_path,
        f"UPDATE attempts SET total_ms = 30000 WHERE request_id IN ({ids} DESC LIMIT 1 OFFSET 1)",
    )
    sql(
        tmp_path,
        f"UPDATE requests SET usage_estimated = 1 WHERE id IN ({ids} DESC LIMIT 1 OFFSET 1)",
    )
    async with gateway_harness(tmp_path) as again:
        kept = again.gateway.speeds.recent[HOSTED].answers
        assert [a.total_ms for a in kept] == [900] * WINDOW


def test_a_hedge_waits_for_the_speed_the_ledger_says_before_the_catalogs() -> None:
    known: dict[tuple[str, str], Speed] = {}
    gw = cast(Any, SimpleNamespace(speeds=SimpleNamespace(get=lambda p, m: known.get((p, m)))))
    prior = SimpleNamespace(latency_prior=SimpleNamespace(ttft_ms_p50=400.0))
    target = cast(Any, SimpleNamespace(provider_id="api", model="hosted/one", entry=prior))
    app = AppConfig()
    assert _hedge_after_s(gw, app, target) == 0.8
    known["api", "hosted/one"] = Speed(ttft_ms=1500.0, output_tps=100.0)
    assert _hedge_after_s(gw, app, target) == 3.0
    prior.latency_prior.ttft_ms_p50 = None
    known.clear()
    assert _hedge_after_s(gw, app, target) == 1.0
