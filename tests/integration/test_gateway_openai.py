from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import respx
from sqlalchemy import select

from support.fixtures import fixture, response_for
from support.gateway import CATALOG, FAST_PROFILE, gateway_harness
from switchyard.execution.records import decompress
from switchyard.telemetry.ledger.schema import attempts, feedback, payloads, requests

USER = [{"role": "user", "content": "Say hello"}]


def chat(model: str = "fake/small", **kw: Any) -> dict[str, Any]:
    return {"model": model, "messages": kw.pop("messages", USER), **kw}


def sse_chunks(text: str) -> list[Any]:
    out: list[Any] = []
    for line in text.splitlines():
        if line.startswith("data: "):
            data = line[6:]
            out.append(data if data == "[DONE]" else json.loads(data))
    return out


async def rows(h: Any, table: Any) -> list[dict[str, Any]]:
    await h.gateway.ledger.flush()
    async with h.gateway.db.connect() as conn:
        return [dict(r) for r in (await conn.execute(select(table))).mappings().all()]


async def test_plain_request_answers_and_leaves_a_ledger_row(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        resp = await h.client.post("/v1/chat/completions", json=chat())
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["object"] == "chat.completion"
        assert body["choices"][0]["message"]["content"]
        assert body["usage"]["prompt_tokens"] > 0
        assert resp.headers["x-switchyard-model"] == "fake/small"
        assert resp.headers["x-switchyard-provider"] == "fake-local"
        rid = resp.headers["x-switchyard-request-id"]
        (row,) = await rows(h, requests)
        assert row["id"] == rid
        assert row["status"] == "ok"
        assert row["input_tokens"] > 0
        assert row["output_tokens"] > 0
        assert row["total_ms"] is not None
        assert row["final_model"] == "fake/small"
        (attempt,) = await rows(h, attempts)
        assert attempt["backend_id"] == "fake-local"
        (payload,) = await rows(h, payloads)
        assert decompress(payload["request_zst"])["requested_model"] == "fake/small"
        metrics = (await h.client.get("/metrics")).text
        assert (
            'switchyard_requests_total{app="default",inbound="openai_chat",location="local",model="fake/small",status="ok"} 1.0'
            in metrics
        )


async def test_streaming_with_usage(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        resp = await h.client.post(
            "/v1/chat/completions",
            json=chat("fake/large", stream=True, stream_options={"include_usage": True}),
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        chunks = sse_chunks(resp.text)
        assert chunks[-1] == "[DONE]"
        assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
        text = "".join(
            c["choices"][0]["delta"].get("content") or "" for c in chunks[:-1] if c["choices"]
        )
        assert text
        usage = [c for c in chunks[:-1] if c.get("usage")]
        assert usage
        assert usage[0]["usage"]["completion_tokens"] > 0
        (row,) = await rows(h, requests)
        assert row["stream"] == 1
        assert row["output_tokens"] > 0
        assert row["ttft_ms"] is not None
        assert row["status"] == "ok"


async def test_streaming_without_usage_sends_no_usage_chunk(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        resp = await h.client.post("/v1/chat/completions", json=chat(stream=True))
        chunks = sse_chunks(resp.text)
        assert not any(isinstance(c, dict) and c.get("usage") for c in chunks)


async def test_tools_and_json_schema(tmp_path: Path) -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    async with gateway_harness(tmp_path) as h:
        resp = await h.client.post(
            "/v1/chat/completions",
            json=chat(messages=[{"role": "user", "content": "get_weather for Paris"}], tools=tools),
        )
        message = resp.json()["choices"][0]["message"]
        assert resp.json()["choices"][0]["finish_reason"] == "tool_calls"
        call = message["tool_calls"][0]
        assert call["function"]["name"] == "get_weather"
        follow = [
            {"role": "user", "content": "get_weather for Paris"},
            message,
            {"role": "tool", "tool_call_id": call["id"], "content": "sunny"},
        ]
        resp2 = await h.client.post("/v1/chat/completions", json=chat(messages=follow, tools=tools))
        assert resp2.status_code == 200, resp2.text
        assert resp2.json()["choices"][0]["message"]["content"]
        schema = {
            "type": "object",
            "properties": {"ticker": {"type": "string"}, "score": {"type": "number"}},
            "required": ["ticker", "score"],
        }
        resp3 = await h.client.post(
            "/v1/chat/completions",
            json=chat(
                "fake/large",
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "s", "schema": schema, "strict": True},
                },
            ),
        )
        parsed = json.loads(resp3.json()["choices"][0]["message"]["content"])
        assert set(parsed) == {"ticker", "score"}


async def test_errors_map_to_openai_shapes_and_are_recorded(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        unknown = await h.client.post("/v1/chat/completions", json=chat("nope/model"))
        assert unknown.status_code == 404
        assert unknown.json()["error"]["code"] == "not_found"
        bad = await h.client.post("/v1/chat/completions", json=chat(frequency_penalty=0.5))
        assert bad.status_code == 400
        assert bad.json()["error"]["param"] == "frequency_penalty"
        typo = await h.client.post("/v1/chat/completions", json=chat(switchyard={"polcy": "x"}))
        assert typo.json()["error"]["param"] == "switchyard.polcy"
        header = await h.client.post(
            "/v1/chat/completions", json=chat(), headers={"x-switchyard-quality-floor": "high"}
        )
        assert header.json()["error"]["param"] == "x-switchyard-quality-floor"
        junk = await h.client.post("/v1/chat/completions", content=b"{not json")
        assert junk.status_code == 400
        not_obj = await h.client.post("/v1/chat/completions", content=b"[1]")
        assert not_obj.status_code == 400
        # NaN and invalid UTF-8 are not JSON, which orjson enforced and the standard library
        # does only when told to (ADR 0030).
        nan = b'{"model": "fake/small", "messages": [], "temperature": NaN}'
        for raw in (nan, b'{"model": "\xff"}'):
            refused = await h.client.post("/v1/chat/completions", content=raw)
            assert refused.status_code == 400
            assert refused.json()["error"]["param"] == "body"
        # Several answers are served now (design section 5.1), but no more than the limit.
        n2 = await h.client.post("/v1/chat/completions", json=chat(n=17))
        assert n2.status_code == 400
        # Only the unknown model reached the pipeline, because the other refusals came from
        # checks of the body itself, which the ledger does not record.
        statuses = sorted(r["http_status"] for r in await rows(h, requests))
        assert statuses == [404]


async def test_auth_with_both_headers_and_app_override(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, auth="keys") as h:
        assert (await h.client.post("/v1/chat/completions", json=chat())).status_code == 401
        bad = await h.client.post(
            "/v1/chat/completions", json=chat(), headers={"authorization": "Bearer syk_" + "x" * 43}
        )
        assert bad.status_code == 401
        assert bad.json()["error"]["code"] == "invalid_api_key"
        ok = await h.client.post("/v1/chat/completions", json=chat(), headers=h.headers())
        assert ok.status_code == 200
        assert (
            await h.client.post(
                "/v1/chat/completions", json=chat(), headers={"x-api-key": h.key or ""}
            )
        ).status_code == 200
        as_eval = await h.client.post(
            "/v1/chat/completions",
            json=chat(
                metadata={"eval_item_id": "i1", "eval_task": "chat", "eval_gold": "the gold"}
            ),
            headers={**h.headers(), "x-switchyard-app": "eval"},
        )
        assert as_eval.status_code == 200
        assert as_eval.json()["choices"][0]["message"]["content"] in (
            "the gold",
            "I am not sure about this one.",
        )
        denied = await h.client.post(
            "/v1/chat/completions",
            json=chat(),
            headers={**h.headers(), "x-switchyard-app": "other"},
        )
        assert denied.status_code == 403
        models = (await h.client.get("/v1/models", headers=h.headers())).json()
        assert [m["id"] for m in models["data"]] == ["fake/small", "fake/large"]


async def test_eval_metadata_is_ignored_outside_the_eval_app(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        resp = await h.client.post(
            "/v1/chat/completions",
            json=chat(
                metadata={"eval_item_id": "i1", "eval_task": "chat", "eval_gold": "GOLD-TOKEN"}
            ),
        )
        assert "GOLD-TOKEN" not in resp.json()["choices"][0]["message"]["content"]


async def test_health_readiness_and_metrics_token(tmp_path: Path) -> None:
    async with gateway_harness(
        tmp_path, overrides={"telemetry": {"metrics": {"bearer_token": "metrics-token-value"}}}
    ) as h:
        assert (await h.client.get("/healthz")).json() == {"status": "ok"}
        ready = await h.client.get("/readyz")
        assert ready.status_code == 200
        assert ready.json()["ready"] is True
        assert (await h.client.get("/metrics")).status_code == 401
        assert (
            await h.client.get("/metrics", headers={"authorization": "Bearer metrics-token-value"})
        ).status_code == 200


async def test_midstream_drop_sends_an_error_chunk(tmp_path: Path) -> None:
    profile = tmp_path / "drop.yaml"
    profile.write_text(
        "models:\n  fake/small:\n    failures: {midstream_drop_rate: 1.0}\n    verbosity: {mean_tokens: 60, sd_tokens: 1}\n  fake/large: {}\ntime_scale: 0.0\n"
    )
    async with gateway_harness(tmp_path, profile=profile) as h:
        resp = await h.client.post("/v1/chat/completions", json=chat(stream=True))
        chunks = sse_chunks(resp.text)
        assert chunks[-1] != "[DONE]"
        assert chunks[-1]["error"]["code"] == "stream_interrupted"
        (row,) = await rows(h, requests)
        assert row["status"] == "error"
        assert row["error_code"] == "stream_interrupted"
        failed = await h.client.post("/v1/chat/completions", json=chat())
        assert failed.status_code == 502


OPENAI_ENTRY = """
- model: openai/gpt-test
  provider_family: openai
  as_of: 2026-12-09
  source: https://developers.openai.com/api/docs/models/gpt-6-luna
  capabilities: {context_window: 1050000, max_output_tokens: 128000, tools: parallel, structured_output: native, vision: true, reasoning: effort, logprobs: null, streaming_usage: true, sampling: false}
  price: {input_per_mtok: 0.10, output_per_mtok: 0.50}
  cache: {mode: automatic, read_multiplier: 0.1, write_multipliers: {"30m": 1.25}}
"""


@respx.mock
async def test_an_openai_model_takes_tools_through_the_responses_api(tmp_path: Path) -> None:
    # Regression: OpenAI's GPT-6 models refuse function tools over Chat Completions, so a
    # request with tools for one of them came back as `upstream_error`.
    route = respx.post("https://api.openai.test/v1/responses").mock(
        side_effect=[
            response_for(fixture("openai_responses", "tool_calls")),
            response_for(fixture("openai_responses", "stream_text")),
        ]
    )
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(CATALOG.read_text() + OPENAI_ENTRY)
    overrides = {
        "catalog": str(catalog),
        "providers": [
            {"id": "fake-local", "kind": "fake", "profile_file": str(FAST_PROFILE), "local": True},
            {
                "id": "openai",
                "kind": "openai_responses",
                "base_url": "https://api.openai.test/v1",
                "api_key": "test-key-not-real",  # pragma: allowlist secret
            },
        ],
        "models": [
            {"id": "fake/small", "provider": "fake-local"},
            {"id": "openai/gpt-test", "provider": "openai", "upstream": "gpt-test"},
        ],
    }
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        resp = await h.client.post(
            "/v1/chat/completions",
            json=chat(
                "openai/gpt-test",
                messages=[{"role": "user", "content": "Weather in Paris and Rome?"}],
                temperature=0,
                tools=[
                    {
                        "type": "function",
                        "function": {"name": "get_weather", "parameters": {"type": "object"}},
                    }
                ],
                switchyard={"session_id": "s-1"},
            ),
        )
        assert resp.status_code == 200, resp.text
        choice = resp.json()["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        assert [c["id"] for c in choice["message"]["tool_calls"]] == ["call_paris", "call_rome"]
        body = json.loads(route.calls[0].request.content)
        assert body["model"] == "gpt-test"
        assert body["store"] is False
        assert body["tools"][0]["name"] == "get_weather"
        assert "temperature" not in body
        # The cache plan gives OpenAI's automatic cache a key, as on Chat Completions.
        assert body["prompt_cache_key"]
        streamed = await h.client.post(
            "/v1/chat/completions", json=chat("openai/gpt-test", stream=True)
        )
        assert '"content":"Hel"' in streamed.text
        assert streamed.text.rstrip().endswith("data: [DONE]")
        attempt_rows = await rows(h, attempts)
        assert [json.loads(r["transforms_json"] or "[]") for r in attempt_rows] == [
            ["dropped_sampling_params"],
            [],
        ]


async def test_n_answers_come_back_as_numbered_choices(tmp_path: Path) -> None:
    # Regression: a request with `n` above 1 got a 400 on every model, because the
    # canonical response holds one answer and no provider of ours returns several.
    async with gateway_harness(tmp_path) as h:
        resp = await h.client.post("/v1/chat/completions", json=chat(n=3, seed=7))
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert [c["index"] for c in body["choices"]] == [0, 1, 2]
        assert all(c["message"]["content"] for c in body["choices"])
        ids = resp.headers["x-switchyard-samples"].split(",")
        assert len(ids) == 3
        assert ids[0] == resp.headers["x-switchyard-request-id"]
        ledger = {r["id"]: r for r in await rows(h, requests)}
        assert set(ids) <= set(ledger)
        assert body["usage"]["prompt_tokens"] == sum(ledger[i]["input_tokens"] for i in ids)
        tagged = [json.loads(ledger[i]["tags_json"] or "{}") for i in ids]
        assert tagged[0] == {}
        assert [t.get("sample") for t in tagged[1:]] == ["1", "2"]
        assert {t.get("sample_of") for t in tagged[1:]} == {ids[0]}
        # A seed moves on by one for each extra answer, so the answers can differ.
        seeds = [
            decompress(p["request_zst"])["params"]["seed"]
            for p in await rows(h, payloads)
            if p["request_id"] in ids
        ]
        assert sorted(seeds) == [7, 8, 9]


async def test_routed_n_answers_all_come_from_the_model_of_the_first(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        resp = await h.client.post(
            "/v1/chat/completions",
            json=chat("switchyard/auto", n=4, switchyard={"include_trace": True}),
        )
        assert resp.status_code == 200, resp.text
        assert len(resp.json()["choices"]) == 4
        assert len(resp.json()["switchyard"]["samples"]) == 3
        ids = resp.headers["x-switchyard-samples"].split(",")
        served = {r["final_model"] for r in await rows(h, requests) if r["id"] in ids}
        assert served == {resp.headers["x-switchyard-model"]}


async def test_n_answers_stream_under_their_own_indexes(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        resp = await h.client.post(
            "/v1/chat/completions",
            json=chat(n=2, stream=True, stream_options={"include_usage": True}),
        )
        assert resp.status_code == 200, resp.text
        chunks = sse_chunks(resp.text)
        assert chunks[-1] == "[DONE]"
        choices = [c["choices"][0] for c in chunks[:-1] if c.get("choices")]
        assert {c["index"] for c in choices} == {0, 1}
        assert sorted(c["index"] for c in choices if c["finish_reason"]) == [0, 1]
        usage = [c["usage"] for c in chunks[:-1] if c.get("usage")]
        assert len(usage) == 1
        assert usage[0]["completion_tokens"] > 0


async def test_n_answers_trip_neither_the_loop_guard_nor_the_repeat_watch(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        resp = await h.client.post(
            "/v1/chat/completions", json=chat(n=6, switchyard={"session_id": "s-n"})
        )
        assert resp.status_code == 200, resp.text
        assert len(resp.json()["choices"]) == 6
        await h.gateway.ledger.flush()
        async with h.gateway.db.connect() as conn:
            implicit = (await conn.execute(select(feedback))).mappings().all()
        assert implicit == []
        too_many = await h.client.post("/v1/chat/completions", json=chat(n=17))
        assert too_many.status_code == 400
        assert too_many.json()["error"]["param"] == "n"
        decided = await h.client.post(
            "/v1/chat/completions",
            json=chat("switchyard/auto", n=3, switchyard={"dry_run": True}),
        )
        assert decided.status_code == 200, decided.text
