"""The local fleet against the fake server and fake engines (acceptance checks of M10)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from support.gateway import DEFAULT_PROFILE, gateway_harness
from support.servers import ServerThread
from switchyard.local.scraper import Scraper, metrics_url, parse
from switchyard.providers.fake.engine import FakeEngine
from switchyard.providers.fake.profile import FakeProfile
from switchyard.providers.fake.server import create_fake_app


def fast_file(folder: Path) -> Path:
    raw: dict[str, Any] = yaml.safe_load(Path(DEFAULT_PROFILE).read_text())
    raw["time_scale"] = 0.01
    path = folder / "fast.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def fast_profile() -> FakeProfile:
    raw: dict[str, Any] = yaml.safe_load(Path(DEFAULT_PROFILE).read_text())
    raw["time_scale"] = 0.01
    return FakeProfile.model_validate(raw)


async def test_the_scraper_reads_vllm_named_metrics_from_the_fake_server() -> None:
    engine = FakeEngine(fast_profile())
    server = ServerThread(create_fake_app(engine)).start()
    try:
        base = f"http://127.0.0.1:{server.port}"
        async with httpx.AsyncClient() as client:
            for i in range(3):
                body = {
                    "model": "fake/small",
                    "messages": [{"role": "user", "content": f"hello {i}"}],
                }
                assert (
                    await client.post(f"{base}/v1/chat/completions", json=body)
                ).status_code == 200
            scraper = Scraper(client)
            url = metrics_url(f"{base}/v1", None)
            assert url == f"{base}/metrics"
            health = await scraper.scrape("local", url, now=0.0)
            metrics = health.metrics["fake/small"]
            assert metrics.running == 0
            assert metrics.waiting == 0
            assert metrics.asleep is False
            assert metrics.mean_s("ttft") is not None
            await client.post(f"{base}/sleep", params={"level": 1}, json={})
            again = await scraper.scrape("local", url, now=1.0)
            assert scraper.latest("local", "fake/small") is not None
            assert again.metrics["fake/small"].asleep is True
            dead = Scraper(client)
            for t in range(3):
                await dead.scrape("gone", "http://127.0.0.1:9/metrics", now=float(t))
            assert dead.backends["gone"].degraded
            assert dead.latest("gone", "fake/small") is None
    finally:
        server.stop()


def test_metrics_parse_hit_rates_over_a_minute() -> None:
    text = "\n".join(
        [
            'vllm:num_requests_running{model_name="m"} 3',
            'vllm:num_requests_waiting{model_name="m"} 7',
            'vllm:kv_cache_usage_perc{model_name="m"} 0.5',
            "# TYPE vllm:prefix_cache_queries counter",
            'vllm:prefix_cache_queries_total{model_name="m"} 100',
            "# TYPE vllm:prefix_cache_hits counter",
            'vllm:prefix_cache_hits_total{model_name="m"} 40',
            'vllm:engine_sleep_state{model_name="m",sleep_state="awake"} 1',
            'vllm:unrelated_metric{model_name="m"} 9',
        ]
    )
    parsed = parse(text)["m"]
    assert (parsed.running, parsed.waiting, parsed.kv_usage) == (3, 7, 0.5)
    assert (parsed.prefix_queries, parsed.prefix_hits) == (100, 40)
    assert metrics_url(None, None) is None
    assert metrics_url("http://x:8000", "http://x:9000/m") == "http://x:9000/m"


@pytest.mark.parametrize("policy", ["balanced", "economy"])
async def test_traffic_spills_over_when_the_local_queue_would_break_the_target(
    tmp_path: Path, policy: str
) -> None:
    # Regression: 'economy' looked at the price alone, so it queued behind a local model for ever.
    app = {"policy": policy, "latency_slo_ms": 10_000, "quality_floor": 0.0}
    overrides = {"apps": {"default": app}}
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        # Give both models the same record, so only cost and latency decide.
        for model in ("fake/small", "fake/large"):
            for _ in range(300):
                h.gateway.label_stats.add(model=model, task="qa", family=None, label=0.92)
        body = {
            "model": "switchyard/auto",
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
            "switchyard": {"dry_run": True},
        }
        calm = (await h.client.post("/v1/chat/completions", json=body)).json()["switchyard"][
            "decision"
        ]
        assert calm["plan"]["model"] == "fake/small"
        engine = h.gateway.fake_engines["fake-local"]
        engine.state["fake/small"].running = 32
        engine.state["fake/small"].waiting = 400
        busy = (await h.client.post("/v1/chat/completions", json=body)).json()["switchyard"][
            "decision"
        ]
        assert busy["plan"]["model"] == "fake/large"
        local = next(c for c in busy["candidates"] if c["model"] == "fake/small")
        # About 13.5 s predicted against the 10 s target, which is overshoot 0.47.
        assert local["overshoot"] > 0.3
        calm_local = next(c for c in calm["candidates"] if c["model"] == "fake/small")
        assert calm_local["overshoot"] < 0.01
        assert busy["snapshot"]["backends"]["fake-local|fake/small"]["waiting"] == 400


async def test_sleep_and_wake_transitions_drain_without_losing_a_request(tmp_path: Path) -> None:
    import asyncio

    overrides = {
        "providers": [
            {
                "id": "gpu-a",
                "kind": "fake",
                "profile_file": str(DEFAULT_PROFILE),
                "local": True,
                "residency_group": "gpu0",
            },
            {
                "id": "gpu-b",
                "kind": "fake",
                "profile_file": str(DEFAULT_PROFILE),
                "local": True,
                "residency_group": "gpu0",
            },
        ],
        "models": [
            {"id": "fake/small", "provider": "gpu-a"},
            {"id": "fake/large", "provider": "gpu-b"},
        ],
        "local": {"residency": {"enabled": True, "max_drain_s": 30}},
        "apps": {
            "default": {
                "loop_guard": False,
                "limits": {"rpm": None, "tpm": None, "concurrent": None},
            }
        },
    }
    fast = fast_file(tmp_path)
    for provider in overrides["providers"]:
        provider["profile_file"] = str(fast)
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        gw = h.gateway
        group = gw.residency["gpu-a"]
        assert group is gw.residency["gpu-b"]
        assert gw.fake_engines["gpu-b"].state["fake/large"].asleep

        async def ask(i: int) -> int:
            model = "fake/small" if i % 3 else "fake/large"
            body = {
                "model": model,
                "messages": [{"role": "user", "content": f"question {i}"}],
                "stream": i % 4 == 0,
            }
            resp = await h.client.post("/v1/chat/completions", json=body)
            return resp.status_code

        codes = await asyncio.gather(*(ask(i) for i in range(30)))
        assert codes == [200] * 30
        assert group.switches >= 2
        awake = [
            pid
            for pid in ("gpu-a", "gpu-b")
            if not gw.fake_engines[pid]
            .state["fake/small" if pid == "gpu-a" else "fake/large"]
            .asleep
        ]
        assert awake == [group.awake]


def _replica_overrides(fast: Path) -> dict[str, Any]:
    local = {"kind": "fake", "profile_file": str(fast), "local": True}
    return {
        "providers": [{"id": "gpu-a", **local}, {"id": "gpu-b", **local}],
        "models": [
            {"id": "fake/small", "provider": "gpu-a"},
            {"id": "fake/small", "provider": "gpu-b"},
        ],
        "apps": {
            "default": {
                "loop_guard": False,
                "limits": {"rpm": None, "tpm": None, "concurrent": None},
            }
        },
    }


async def test_replicas_are_ordered_by_prefix_hits_and_queue(tmp_path: Path) -> None:
    overrides = _replica_overrides(fast_file(tmp_path))
    shared = "You are a careful assistant for our billing team. " * 200
    other = "You translate short notes into French and nothing else. " * 200

    def body(system: str, question: str) -> dict[str, Any]:
        return {
            "model": "fake/small",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": question},
            ],
        }

    async with gateway_harness(tmp_path, overrides=overrides) as h:
        gw = h.gateway
        assert gw.replicated == {"fake/small"}
        busy = gw.fake_engines["gpu-a"].state["fake/small"]
        busy.running, busy.waiting = 32, 20
        first = await h.client.post("/v1/chat/completions", json=body(shared, "Why was I billed?"))
        # A full queue on gpu-a sends the first prompt to gpu-b, which now caches its prefix.
        assert first.headers["x-switchyard-provider"] == "gpu-b"
        busy.running, busy.waiting = 0, 0
        again = await h.client.post("/v1/chat/completions", json=body(shared, "And the refund?"))
        assert again.headers["x-switchyard-provider"] == "gpu-b"
        assert gw.prefix_index("gpu-a").entries == {}
        fresh = await h.client.post("/v1/chat/completions", json=body(other, "Bonjour"))
        # With no prefix anywhere and equal load, config order decides.
        assert fresh.headers["x-switchyard-provider"] == "gpu-a"


async def test_one_backend_per_model_is_left_alone(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        assert h.gateway.replicated == set()
        body = {"model": "fake/small", "messages": [{"role": "user", "content": "hi"}]}
        assert (await h.client.post("/v1/chat/completions", json=body)).status_code == 200
        assert h.gateway.prefix_indexes == {}


async def test_a_sleeping_backend_shows_its_wake_time_in_the_snapshot(tmp_path: Path) -> None:
    fast = fast_file(tmp_path)
    overrides = {
        "providers": [
            {"id": "gpu-a", "kind": "fake", "profile_file": str(fast), "local": True, "residency_group": "gpu0"},
            {"id": "gpu-b", "kind": "fake", "profile_file": str(fast), "local": True, "residency_group": "gpu0"},
        ],
        "models": [
            {"id": "fake/small", "provider": "gpu-a"},
            {"id": "fake/large", "provider": "gpu-b"},
        ],
        "local": {"residency": {"enabled": True}},
    }  # fmt: skip
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        body = {
            "model": "switchyard/auto",
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "switchyard": {"dry_run": True},
        }
        decision = (await h.client.post("/v1/chat/completions", json=body)).json()["switchyard"][
            "decision"
        ]
        backends = decision["snapshot"]["backends"]
        wake = h.gateway.fake_engines["gpu-b"].profile.models["fake/large"].sleep.wake_ms / 1000
        assert backends["gpu-b|fake/large"]["asleep"] is True
        assert backends["gpu-b|fake/large"]["wake_s"] == wake
        assert backends["gpu-a|fake/small"]["asleep"] is False
        assert backends["gpu-a|fake/small"]["wake_s"] == 0.0
