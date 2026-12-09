from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import respx
from sqlalchemy import select

from support.fixtures import fixture, response_for
from support.gateway import CATALOG, FAST_PROFILE, gateway_harness
from switchyard.execution.gateway import Wiring
from switchyard.providers.fake.engine import FakeEngine
from switchyard.providers.fake.profile import load_profile
from switchyard.providers.fake.server import create_fake_app
from switchyard.telemetry.ledger.schema import attempts, requests

TEST_KEY = "test-key-not-real"  # pragma: allowlist secret
ANTHROPIC_ENTRY = """
- model: anthropic/claude-test
  provider_family: anthropic
  as_of: 2026-11-30
  source: https://platform.claude.com/docs/en/about-claude/pricing
  capabilities: {context_window: 1000000, max_output_tokens: 128000, tools: parallel, structured_output: native, vision: true, reasoning: effort, logprobs: false, streaming_usage: true, forced_tool_choice: false, mid_conversation_system: true}
  price: {input_per_mtok: 2.0, output_per_mtok: 10.0}
  cache: {mode: explicit, read_multiplier: 0.05, write_multipliers: {"5m": 1.25, "1h": 2.0}, min_cacheable_tokens: 512, max_breakpoints: 4}
"""


def anthropic_body(**kw: Any) -> dict[str, Any]:
    return {
        "model": kw.pop("model", "fake/small"),
        "max_tokens": kw.pop("max_tokens", 256),
        "messages": kw.pop("messages", [{"role": "user", "content": "Say hello"}]),
        **kw,
    }


def events_of(text: str) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    name = ""
    for line in text.splitlines():
        if line.startswith("event: "):
            name = line[7:]
        elif line.startswith("data: "):
            out.append((name, json.loads(line[6:])))
    return out


async def test_messages_on_fakes(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        resp = await h.client.post("/v1/messages", json=anthropic_body(system="Be brief."))
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["type"] == "message"
        assert body["id"].startswith("msg_")
        assert body["content"][0]["type"] == "text"
        assert body["stop_reason"] == "end_turn"
        assert body["usage"]["output_tokens"] > 0
        assert resp.headers["x-switchyard-model"] == "fake/small"
        await h.gateway.ledger.flush()
        async with h.gateway.db.connect() as conn:
            row = (await conn.execute(select(requests))).mappings().one()
        assert row["inbound"] == "anthropic_messages"


async def test_streaming_events_in_order(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        resp = await h.client.post(
            "/v1/messages",
            json=anthropic_body(model="fake/large", stream=True, thinking={"type": "adaptive"}),
        )
        names = [n for n, _ in events_of(resp.text)]
        assert names[0] == "message_start"
        assert names[-2:] == ["message_delta", "message_stop"]
        assert "content_block_start" in names
        starts = [
            d["content_block"]["type"]
            for n, d in events_of(resp.text)
            if n == "content_block_start"
        ]
        assert starts[0] == "thinking"
        assert "text" in starts
        signatures = [
            d["delta"]["signature"]
            for n, d in events_of(resp.text)
            if n == "content_block_delta" and d["delta"]["type"] == "signature_delta"
        ]
        assert signatures
        assert signatures[0].startswith("sy:fake:fake/large:")


async def test_tool_use_round_and_count_tokens(tmp_path: Path) -> None:
    tools = [
        {
            "name": "get_weather",
            "description": "weather",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }
    ]
    async with gateway_harness(tmp_path) as h:
        first = (
            await h.client.post(
                "/v1/messages",
                json=anthropic_body(
                    messages=[{"role": "user", "content": "get_weather for Oslo"}], tools=tools
                ),
            )
        ).json()
        assert first["stop_reason"] == "tool_use"
        use = next(b for b in first["content"] if b["type"] == "tool_use")
        assert use["input"] == {"city": "value"}
        follow = [
            {"role": "user", "content": "get_weather for Oslo"},
            {"role": "assistant", "content": first["content"]},
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": use["id"], "content": "sunny"}],
            },
        ]
        second = await h.client.post(
            "/v1/messages", json=anthropic_body(messages=follow, tools=tools)
        )
        assert second.status_code == 200, second.text
        assert second.json()["content"][0]["type"] == "text"
        count = await h.client.post(
            "/v1/messages/count_tokens",
            json={"model": "fake/small", "messages": [{"role": "user", "content": "hello there"}]},
        )
        assert count.json()["input_tokens"] > 0


async def test_errors_use_the_anthropic_shape(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, auth="keys") as h:
        missing = await h.client.post("/v1/messages", json=anthropic_body())
        assert missing.status_code == 401
        assert missing.json()["error"]["type"] == "authentication_error"
        assert missing.json()["type"] == "error"
        unknown = await h.client.post(
            "/v1/messages", json=anthropic_body(model="nope/x"), headers={"x-api-key": h.key or ""}
        )
        assert unknown.status_code == 404
        assert unknown.json()["error"]["type"] == "not_found_error"
        assert unknown.json()["request_id"]
        bad = await h.client.post(
            "/v1/messages", json=anthropic_body(top_logprobs=2), headers={"x-api-key": h.key or ""}
        )
        assert bad.status_code == 400
        assert bad.json()["error"]["type"] == "invalid_request_error"


def _anthropic_config(tmp_path: Path) -> dict[str, Any]:
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(CATALOG.read_text() + ANTHROPIC_ENTRY)
    return {
        "catalog": str(catalog),
        "providers": [
            {"id": "fake-local", "kind": "fake", "profile_file": str(FAST_PROFILE), "local": True},
            {
                "id": "anthropic",
                "kind": "anthropic",
                "base_url": "https://api.anthropic.test",
                "api_key": TEST_KEY,
            },  # pragma: allowlist secret
        ],
        "models": [
            {"id": "fake/small", "provider": "fake-local"},
            {"id": "anthropic/claude-test", "provider": "anthropic", "upstream": "claude-test"},
        ],
    }


@respx.mock
async def test_openai_client_reaches_an_anthropic_backed_model(tmp_path: Path) -> None:
    route = respx.post("https://api.anthropic.test/v1/messages").mock(
        side_effect=[
            response_for(fixture("anthropic", "tool_use")),
            response_for(fixture("anthropic", "stream_text")),
        ]
    )
    async with gateway_harness(tmp_path, overrides=_anthropic_config(tmp_path)) as h:
        resp = await h.client.post(
            "/v1/chat/completions",
            json={
                "model": "anthropic/claude-test",
                "messages": [{"role": "user", "content": "weather?"}],
                "temperature": 0,
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "get_weather", "parameters": {"type": "object"}},
                    }
                ],
            },
        )
        assert resp.status_code == 200, resp.text
        choice = resp.json()["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        assert json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]) == {
            "location": "San Francisco, CA"
        }
        sent = json.loads(route.calls[0].request.content)
        assert sent["model"] == "claude-test"
        assert "temperature" not in sent
        assert sent["tools"][0]["input_schema"] == {"type": "object"}
        stream = await h.client.post(
            "/v1/chat/completions",
            json={
                "model": "anthropic/claude-test",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        text = stream.text
        assert '"content":"Hello"' in text
        assert '"completion_tokens":15' in text
        assert text.rstrip().endswith("data: [DONE]")


@respx.mock
async def test_translation_losses_reach_the_ledger_the_trace_and_the_metric(
    tmp_path: Path,
) -> None:
    # Regression: the adapters dropped the names of what translation lost, so although
    # design section 6.3 says each request records them, no attempt row or metric had one.
    respx.post("https://api.anthropic.test/v1/messages").mock(
        side_effect=[
            response_for(fixture("anthropic", "text")),
            response_for(fixture("anthropic", "stream_text")),
        ]
    )
    asked = {
        "model": "anthropic/claude-test",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0,
    }
    async with gateway_harness(tmp_path, overrides=_anthropic_config(tmp_path)) as h:
        resp = await h.client.post(
            "/v1/chat/completions", json={**asked, "switchyard": {"include_trace": True}}
        )
        assert resp.status_code == 200, resp.text
        trace = resp.json()["switchyard"]
        assert "dropped_sampling_params" in trace["context_transforms"]
        assert trace["attempts"][0]["transforms"] == ["dropped_sampling_params"]
        streamed = await h.client.post("/v1/chat/completions", json={**asked, "stream": True})
        assert streamed.text.rstrip().endswith("data: [DONE]")
        await h.gateway.ledger.flush()
        async with h.gateway.db.connect() as conn:
            rows = (await conn.execute(select(attempts.c.transforms_json))).scalars().all()
        assert [json.loads(r) for r in rows] == [["dropped_sampling_params"]] * 2
        metrics = (await h.client.get("/metrics")).text
        assert 'switchyard_context_transforms_total{kind="dropped_sampling_params"} 2.0' in metrics


async def test_anthropic_adapter_and_openai_adapter_against_the_fake_server(tmp_path: Path) -> None:
    app = create_fake_app(FakeEngine(load_profile(FAST_PROFILE)))
    overrides = {
        "providers": [
            {
                "id": "fake-local",
                "kind": "openai_compat",
                "profile": "vllm",
                "base_url": "http://fake.test/v1",
                "local": True,
                "pass_eval_metadata": True,
            },
            {"id": "fake-api", "kind": "anthropic", "base_url": "http://fake.test"},
        ],
    }
    wiring = Wiring(
        transports={
            "fake-local": httpx.ASGITransport(app=app),
            "fake-api": httpx.ASGITransport(app=app),
        }
    )
    async with gateway_harness(tmp_path, overrides=overrides, wiring=wiring) as h:
        via_openai = await h.client.post("/v1/messages", json=anthropic_body(model="fake/small"))
        assert via_openai.status_code == 200, via_openai.text
        via_anthropic = await h.client.post(
            "/v1/chat/completions",
            json={
                "model": "fake/large",
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "s",
                        "schema": {
                            "type": "object",
                            "properties": {"a": {"type": "integer"}},
                            "required": ["a"],
                        },
                    },
                },
            },
        )
        assert via_anthropic.status_code == 200, via_anthropic.text
        assert set(json.loads(via_anthropic.json()["choices"][0]["message"]["content"])) == {"a"}
        streamed = await h.client.post(
            "/v1/messages", json=anthropic_body(model="fake/large", stream=True)
        )
        assert [n for n, _ in events_of(streamed.text)][-1] == "message_stop"
