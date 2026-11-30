"""M3 acceptance checks for failure handling (design sections 12 and 19)."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import yaml

from support.gateway import gateway_harness
from switchyard.core.clock import ManualClock


def profile(
    tmp_path: Path,
    name: str,
    *,
    failures: dict[str, float] | None = None,
    latency: dict[str, float] | None = None,
    time_scale: float = 0.0,
    words: int = 60,
) -> str:
    small: dict[str, Any] = {
        "skills": {"default": 0.7},
        "verbosity": {"mean_tokens": words, "sd_tokens": 1},
    }
    if failures:
        small["failures"] = failures
    if latency:
        small["latency"] = latency
    path = tmp_path / f"{name}.yaml"
    path.write_text(
        yaml.safe_dump(
            {"models": {"fake/small": small, "fake/large": {}}, "time_scale": time_scale}
        )
    )
    return str(path)


def replicas(
    tmp_path: Path, *specs: tuple[str, dict[str, Any]], extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    providers = [
        {"id": name, "kind": "fake", "profile_file": profile(tmp_path, name, **kw), "local": True}
        for name, kw in specs
    ]
    out: dict[str, Any] = {
        "providers": providers,
        "models": [{"id": "fake/small", "provider": name} for name, _ in specs],
    }
    out.update(extra or {})
    return out


def chat(**kw: Any) -> dict[str, Any]:
    return {
        "model": "fake/small",
        "messages": kw.pop("messages", [{"role": "user", "content": "hello there"}]),
        **kw,
    }


def anthropic(**kw: Any) -> dict[str, Any]:
    return {
        "model": "fake/small",
        "max_tokens": 128,
        "messages": kw.pop("messages", [{"role": "user", "content": "hello there"}]),
        **kw,
    }


async def test_thirty_percent_errors_still_succeed(tmp_path: Path) -> None:
    clock = ManualClock()
    specs = [(f"fake-{c}", {"failures": {"error_rate": 0.3}}) for c in "abc"]
    async with gateway_harness(tmp_path, overrides=replicas(tmp_path, *specs), clock=clock) as h:
        for i in range(100):
            resp = await h.client.post(
                "/v1/chat/completions",
                json=chat(
                    messages=[{"role": "user", "content": f"question {i}"}], stream=i % 2 == 0
                ),
            )
            assert resp.status_code == 200, resp.text
            assert "error" not in resp.text[:2000] or i % 2 == 0
        metrics = (await h.client.get("/metrics")).text
        assert "switchyard_retries_total" in metrics
        assert "switchyard_fallbacks_total" in metrics
        assert sum(clock.sleeps) < 600


async def test_breaker_opens_skips_and_half_opens(tmp_path: Path) -> None:
    clock = ManualClock()
    overrides = replicas(tmp_path, ("fake-a", {"failures": {"error_rate": 1.0}}), ("fake-b", {}))
    async with gateway_harness(tmp_path, overrides=overrides, clock=clock) as h:
        for _ in range(3):
            resp = await h.client.post("/v1/chat/completions", json=chat())
            assert resp.status_code == 200
            assert resp.headers["x-switchyard-provider"] == "fake-b"
        breaker = h.gateway.breaker("fake-a", "fake/small")
        assert breaker.current_state() == "open"
        attempts_before = len(h.gateway.breakers)
        metrics = (await h.client.get("/metrics")).text
        assert 'switchyard_breaker_state{backend="fake-a",model="fake/small"} 2.0' in metrics
        clock.advance(breaker.open_for_s)
        assert breaker.current_state() == "half_open"
        resp = await h.client.post("/v1/chat/completions", json=chat())
        assert resp.headers["x-switchyard-provider"] == "fake-b"
        assert breaker.current_state() == "open"
        assert breaker.open_for_s == 60
        assert len(h.gateway.breakers) == attempts_before


async def test_drop_before_the_first_token_falls_back_transparently(tmp_path: Path) -> None:
    overrides = replicas(
        tmp_path, ("fake-a", {"failures": {"early_drop_rate": 1.0}}), ("fake-b", {})
    )
    async with gateway_harness(tmp_path, overrides=overrides, clock=ManualClock()) as h:
        resp = await h.client.post("/v1/chat/completions", json=chat(stream=True))
        assert resp.status_code == 200
        assert resp.headers["x-switchyard-provider"] == "fake-b"
        assert resp.text.rstrip().endswith("data: [DONE]")
        messages = await h.client.post("/v1/messages", json=anthropic(stream=True))
        assert "event: error" not in messages.text
        assert messages.headers["x-switchyard-provider"] == "fake-b"


async def test_drop_after_the_first_token_ends_both_formats_with_an_error(tmp_path: Path) -> None:
    overrides = replicas(
        tmp_path, ("fake-a", {"failures": {"midstream_drop_rate": 1.0}}), ("fake-b", {})
    )
    async with gateway_harness(tmp_path, overrides=overrides, clock=ManualClock()) as h:
        openai = await h.client.post("/v1/chat/completions", json=chat(stream=True))
        last = [line for line in openai.text.splitlines() if line.startswith("data: ")][-1]
        assert json.loads(last[6:])["error"]["code"] == "stream_interrupted"
        messages = await h.client.post("/v1/messages", json=anthropic(stream=True))
        assert "event: error" in messages.text
        assert "message_stop" not in messages.text


async def test_slow_first_token_falls_back_after_the_ttft_timeout(tmp_path: Path) -> None:
    extra = {"reliability": {"timeouts": {"local": {"ttft_s": 0.2}}}}
    overrides = replicas(
        tmp_path,
        ("fake-a", {"failures": {"timeout_rate": 1.0, "hang_s": 5}}),
        ("fake-b", {}),
        extra=extra,
    )
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        started = time.monotonic()
        resp = await h.client.post("/v1/chat/completions", json=chat(stream=True))
        assert resp.headers["x-switchyard-provider"] == "fake-b"
        assert time.monotonic() - started < 3


async def test_runaway_agent_gets_loop_detected_after_five_repeats(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        body = chat(switchyard={"session_id": "agent-1"})
        for _ in range(4):
            assert (await h.client.post("/v1/chat/completions", json=body)).status_code == 200
        fifth = await h.client.post("/v1/chat/completions", json=body)
        assert fifth.status_code == 403
        assert fifth.json()["error"]["code"] == "loop_detected"
        sixth = await h.client.post(
            "/v1/messages", json=anthropic(switchyard={"session_id": "agent-2"})
        )
        assert sixth.status_code == 200
        for _ in range(4):
            await h.client.post(
                "/v1/messages", json=anthropic(switchyard={"session_id": "agent-2"})
            )
        blocked = await h.client.post(
            "/v1/messages", json=anthropic(switchyard={"session_id": "agent-2"})
        )
        assert blocked.status_code == 403
        assert blocked.json()["error"]["type"] == "permission_error"
        assert "switchyard_loop_detected_total" in (await h.client.get("/metrics")).text


async def test_global_cap_sheds_with_retry_after(tmp_path: Path) -> None:
    extra = {"reliability": {"admission": {"global_max_inflight": 1}}}
    overrides = replicas(
        tmp_path,
        ("fake-a", {"latency": {"ttft_ms_base": 400, "tpot_ms": 0}, "time_scale": 1.0}),
        extra=extra,
    )
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        slow = asyncio.create_task(h.client.post("/v1/chat/completions", json=chat()))
        await asyncio.sleep(0.1)
        shed = await h.client.post("/v1/chat/completions", json=chat())
        assert shed.status_code == 503
        assert shed.json()["error"]["code"] == "overloaded"
        assert 1 <= int(shed.headers["retry-after"]) <= 5
        shed_anthropic = await h.client.post("/v1/messages", json=anthropic())
        assert shed_anthropic.status_code == 529
        assert shed_anthropic.json()["error"]["type"] == "overloaded_error"
        assert (await slow).status_code == 200


async def test_client_rate_limit_and_size_limit(tmp_path: Path) -> None:
    extra = {
        "apps": {"default": {"limits": {"rpm": 2}}},
        "reliability": {"limits": {"max_messages": 2}},
    }
    async with gateway_harness(tmp_path, overrides=extra) as h:
        for i in range(2):
            assert (
                await h.client.post(
                    "/v1/chat/completions",
                    json=chat(messages=[{"role": "user", "content": str(i)}]),
                )
            ).status_code == 200
        limited = await h.client.post("/v1/chat/completions", json=chat())
        assert limited.status_code == 429
        assert int(limited.headers["retry-after"]) >= 1
    async with gateway_harness(
        tmp_path / "b", overrides={"reliability": {"limits": {"max_messages": 2}}}
    ) as h:
        many = [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
        ]
        too_big = await h.client.post("/v1/chat/completions", json=chat(messages=many))
        assert too_big.status_code == 413
        assert too_big.json()["error"]["code"] == "request_too_large"


async def test_upstream_rate_limit_makes_the_model_infeasible(tmp_path: Path) -> None:
    overrides = replicas(tmp_path, ("fake-a", {}))
    overrides["providers"][0]["rate_limits"] = {"rpm": 1}
    async with gateway_harness(tmp_path, overrides=overrides, clock=ManualClock()) as h:
        assert (await h.client.post("/v1/chat/completions", json=chat())).status_code == 200
        second = await h.client.post(
            "/v1/chat/completions", json=chat(messages=[{"role": "user", "content": "again"}])
        )
        assert second.status_code == 422
        assert second.json()["switchyard"]["reasons"] == {"fake-a/fake/small": "rate_limited"}


async def test_retry_after_is_honored(tmp_path: Path) -> None:
    clock = ManualClock()
    overrides = replicas(
        tmp_path, ("fake-a", {"failures": {"rate_limit_rate": 1.0, "retry_after_s": 2}})
    )
    async with gateway_harness(tmp_path, overrides=overrides, clock=clock) as h:
        resp = await h.client.post("/v1/chat/completions", json=chat())
        assert resp.status_code == 502
        assert clock.sleeps[-2:] == [2.0, 2.0]


async def test_hedging_races_a_slow_primary(tmp_path: Path) -> None:
    extra = {"apps": {"default": {"hedge": {"enabled": True, "after_ms": 20}}}}
    overrides = replicas(
        tmp_path,
        ("fake-a", {"latency": {"ttft_ms_base": 1500, "tpot_ms": 0}, "time_scale": 1.0}),
        ("fake-b", {}),
        extra=extra,
    )
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        started = time.monotonic()
        resp = await h.client.post("/v1/chat/completions", json=chat())
        assert resp.headers["x-switchyard-provider"] == "fake-b"
        streamed = await h.client.post(
            "/v1/chat/completions",
            json=chat(stream=True, messages=[{"role": "user", "content": "other"}]),
        )
        assert streamed.headers["x-switchyard-provider"] == "fake-b"
        assert time.monotonic() - started < 1.2
        assert h.gateway.admission.backend_load("fake-a") == 0


async def test_gateway_starts_and_stops_promptly(tmp_path: Path) -> None:
    async with asyncio.timeout(10):
        async with gateway_harness(tmp_path) as h:
            assert (await h.client.get("/healthz")).status_code == 200
