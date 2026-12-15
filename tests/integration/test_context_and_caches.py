"""Context fitting, sessions and response caches through the gateway (M9)."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import httpx
import respx
from sqlalchemy import select

from support.gateway import gateway_harness
from switchyard.telemetry.ledger.schema import attempts, requests


def ask(text: str, model: str = "fake/small", **kw: Any) -> dict[str, Any]:
    return {"model": model, "messages": [{"role": "user", "content": text}], "temperature": 0, **kw}


async def rows(h: Any, table: Any) -> list[dict[str, Any]]:
    await h.gateway.ledger.flush()
    async with h.gateway.db.connect() as conn:
        return [dict(r) for r in (await conn.execute(select(table))).mappings().all()]


async def test_the_exact_cache_answers_a_repeat_without_calling_a_model(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        first = await h.client.post("/v1/chat/completions", json=ask("Name a prime number"))
        second = await h.client.post("/v1/chat/completions", json=ask("Name a prime number"))
        assert first.headers["x-switchyard-cache"] == "miss"
        assert second.headers["x-switchyard-cache"] == "exact"
        assert second.json()["choices"][0]["message"] == first.json()["choices"][0]["message"]
        assert second.headers["x-switchyard-cost-usd"] == "0.000000000"
        assert len(await rows(h, attempts)) == 1
        assert sorted(r["cache_result"] for r in await rows(h, requests)) == ["exact", "miss"]
        off = await h.client.post(
            "/v1/chat/completions", json=ask("Name a prime number", switchyard={"cache": "off"})
        )
        assert off.headers["x-switchyard-cache"] == "miss"
        warm = await h.client.post(
            "/v1/chat/completions", json=ask("Name a prime number", temperature=0.7)
        )
        assert warm.headers["x-switchyard-cache"] == "miss"
        # Only the two lookups the cache was allowed to make are counted.
        registry = h.gateway.metrics.registry
        counted = "switchyard_response_cache_total"
        assert registry.get_sample_value(counted, {"type": "exact", "result": "hit"}) == 1
        assert registry.get_sample_value(counted, {"type": "exact", "result": "miss"}) == 1


async def test_the_semantic_cache_serves_rephrasings_but_never_near_misses(tmp_path: Path) -> None:
    overrides = {"apps": {"default": {"cache": {"exact": False, "semantic": True}}}}
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        first = await h.client.post(
            "/v1/chat/completions", json=ask("What is the capital of France?")
        )
        same = await h.client.post(
            "/v1/chat/completions",
            json=ask("what is the capital of France?", switchyard={"include_trace": True}),
        )
        near = await h.client.post(
            "/v1/chat/completions", json=ask("What is the capital of Spain?")
        )
        assert first.headers["x-switchyard-cache"] == "miss"
        assert same.headers["x-switchyard-cache"] == "semantic"
        assert near.headers["x-switchyard-cache"] == "miss"
        summary = (
            await h.client.get(f"/v1/requests/{same.headers['x-switchyard-request-id']}")
        ).json()
        assert summary["cache"]["matched_request"] == first.headers["x-switchyard-request-id"]
        assert summary["cache"]["similarity"] > 0.97


async def test_a_session_remembers_its_model(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        body = {
            "model": "switchyard/auto",
            "messages": [{"role": "user", "content": "hello"}],
            "switchyard": {"session_id": "s-1", "include_trace": True},
        }
        first = await h.client.post("/v1/chat/completions", json=body)
        second = await h.client.post(
            "/v1/chat/completions",
            json={
                **body,
                "messages": [
                    *body["messages"],
                    {"role": "assistant", "content": "hi"},
                    {"role": "user", "content": "again"},
                ],
            },
        )
        chosen = first.headers["x-switchyard-model"]
        assert second.json()["switchyard"]["decision"]["features"]["session_model"] == chosen
        assert len(h.gateway.sessions) == 1


async def test_fitting_rescues_a_candidate_whose_window_overflows(tmp_path: Path) -> None:
    huge = "rows " * 60_000
    messages = [
        {"role": "user", "content": "Audit these query results."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "query", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": huge},
        {"role": "user", "content": "And the next step?"},
        {"role": "assistant", "content": "Working on it."},
        {"role": "user", "content": "Summarize."},
    ]
    tools = [{"type": "function", "function": {"name": "query", "parameters": {"type": "object"}}}]
    body = {
        "model": "switchyard/auto",
        "messages": messages,
        "tools": tools,
        "switchyard": {"dry_run": True},
    }
    async with gateway_harness(tmp_path) as h:
        plain = (await h.client.post("/v1/chat/completions", json=body)).json()["switchyard"][
            "decision"
        ]
        small = next(c for c in plain["candidates"] if c["model"] == "fake/small")
        assert small["eliminated"] == "context_overflow"
    overrides = {"apps": {"default": {"allow_context_transform": True}}}
    async with gateway_harness(tmp_path / "fit", overrides=overrides) as h:
        fitted = (await h.client.post("/v1/chat/completions", json=body)).json()["switchyard"][
            "decision"
        ]
        small = next(c for c in fitted["candidates"] if c["model"] == "fake/small")
        assert "eliminated" not in small


async def test_the_trace_names_the_fitting_steps_of_the_answer_it_describes(
    tmp_path: Path,
) -> None:
    # Regression: `context_transforms` listed only the decision's own transforms,
    # so an answer whose tool result was trimmed to fit reported none.
    messages = [
        {"role": "user", "content": "Audit these query results."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "query", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "rows " * 60_000},
        {"role": "user", "content": "And the next step?"},
        {"role": "assistant", "content": "Working on it."},
        {"role": "user", "content": "Summarize."},
    ]
    tools = [{"type": "function", "function": {"name": "query", "parameters": {"type": "object"}}}]
    overrides = {
        "apps": {"default": {"allow_context_transform": True, "allowed_models": ["fake/small"]}}
    }
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        resp = await h.client.post(
            "/v1/chat/completions",
            json={
                "model": "switchyard/auto",
                "messages": messages,
                "tools": tools,
                "switchyard": {"include_trace": True},
            },
        )
        assert resp.status_code == 200, resp.text
        assert resp.headers["x-switchyard-model"] == "fake/small"
        assert "tool_result_trimmed" in resp.json()["switchyard"]["context_transforms"]


async def test_a_growing_session_is_compacted_in_the_background(tmp_path: Path) -> None:
    import asyncio

    overrides = {"apps": {"default": {"allow_context_transform": True}}}
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        history: list[dict[str, Any]] = [{"role": "user", "content": "Plan the data migration."}]
        for turn in range(4):
            history += [
                {"role": "assistant", "content": f"Step {turn} notes: " + "detail " * 4_000},
                {"role": "user", "content": f"Continue with step {turn + 1}."},
            ]
            body = {
                "model": "fake/small",
                "messages": history,
                "switchyard": {"session_id": "grow"},
            }
            resp = await h.client.post("/v1/chat/completions", json=body)
            assert resp.status_code == 200, resp.text
        for _ in range(50):
            if not h.gateway.background:
                break
            await asyncio.sleep(0.05)
        sessions = h.gateway.compactions.by_session
        assert sessions, "no checkpoints were made"
        checkpoints = next(iter(sessions.values()))
        assert checkpoints[0].start == 1
        assert all(a.end == b.start for a, b in itertools.pairwise(checkpoints))


async def test_a_private_session_is_never_compacted_by_a_model_off_the_machine(
    tmp_path: Path,
) -> None:
    """The compactor reads the whole history, so a private session needs a local compactor."""
    import asyncio

    overrides = {
        "apps": {"default": {"allow_context_transform": True}},
        "context": {"compaction": {"compactor_model": "fake/large"}},
    }
    for sensitivity, compacted in (("private", False), ("internal", True)):
        async with gateway_harness(tmp_path / sensitivity, overrides=overrides) as h:
            history: list[dict[str, Any]] = [{"role": "user", "content": "Plan the migration."}]
            for turn in range(4):
                history += [
                    {"role": "assistant", "content": f"Step {turn} notes: " + "detail " * 4_000},
                    {"role": "user", "content": f"Continue with step {turn + 1}."},
                ]
                body = {
                    "model": "fake/small",
                    "messages": history,
                    "switchyard": {"session_id": "grow", "sensitivity": sensitivity},
                }
                resp = await h.client.post("/v1/chat/completions", json=body)
                assert resp.status_code == 200, resp.text
            for _ in range(50):
                if not h.gateway.background:
                    break
                await asyncio.sleep(0.05)
            assert bool(h.gateway.compactions.by_session) is compacted, sensitivity


OVERFLOWING = [
    {"role": "user", "content": "Audit these query results."},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "query", "arguments": "{}"}}
        ],
    },
    {"role": "tool", "tool_call_id": "c1", "content": "rows " * 60_000},
    {"role": "user", "content": "And the next step?"},
    {"role": "assistant", "content": "Working on it."},
    {"role": "user", "content": "Summarize."},
]
QUERY_TOOL = [{"type": "function", "function": {"name": "query", "parameters": {"type": "object"}}}]


async def test_a_pinned_prompt_too_long_for_its_window_is_refused_before_any_call(
    tmp_path: Path,
) -> None:
    # Regression: a pinned request skipped the router's window check, so a prompt longer
    # than the model's window reached the upstream and came back as `upstream_error`.
    body = {"model": "fake/small", "messages": OVERFLOWING, "tools": QUERY_TOOL}
    async with gateway_harness(tmp_path) as h:
        resp = await h.client.post("/v1/chat/completions", json=body)
        assert resp.status_code == 400, resp.text
        error = resp.json()["error"]
        assert error["code"] == "context_length_exceeded"
        assert "fake/small has a window of 32,768 tokens" in error["message"]
        assert await rows(h, attempts) == []
        # A prompt that fits is refused too when the output the client asked for does not.
        short = [{"role": "user", "content": "rows " * 24_000}]
        capped = await h.client.post(
            "/v1/chat/completions",
            json={"model": "fake/small", "messages": short, "max_tokens": 20_000},
        )
        assert capped.status_code == 400
        assert "lower max_tokens" in capped.json()["error"]["message"]
        # With no limit from the client, the gateway sends the app's default, so that is what
        # must fit beside the prompt, as it must for a routed request (M27).
        bare = await h.client.post(
            "/v1/chat/completions", json={"model": "fake/small", "messages": short}
        )
        assert bare.status_code == 400
        assert "set a lower max_tokens" in bare.json()["error"]["message"]
        fits = await h.client.post(
            "/v1/chat/completions",
            json={"model": "fake/small", "messages": short, "max_tokens": 500},
        )
        assert fits.status_code == 200, fits.text


async def test_a_pinned_prompt_is_fitted_when_its_app_allows_it(tmp_path: Path) -> None:
    overrides = {"apps": {"default": {"allow_context_transform": True}}}
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        resp = await h.client.post(
            "/v1/chat/completions",
            json={
                "model": "fake/small",
                "messages": OVERFLOWING,
                "tools": QUERY_TOOL,
                "switchyard": {"include_trace": True},
            },
        )
        assert resp.status_code == 200, resp.text
        trace = resp.json()["switchyard"]
        assert "tool_result_trimmed" in trace["decision"]["transforms"]
        assert "tool_result_trimmed" in trace["context_transforms"]


async def test_an_upstream_context_error_reaches_the_client_as_a_400(tmp_path: Path) -> None:
    # Regression: llama.cpp words its context error in its own way, which no pattern knew,
    # and any context error the fallbacks could not rescue came back as a 502.
    overrides = {
        "providers": [
            {
                "id": "llama",
                "kind": "openai_compat",
                "profile": "llamacpp",
                "base_url": "http://llama.test/v1",
                "local": True,
            }
        ],
        "models": [{"id": "fake/small", "provider": "llama"}],
    }
    # The gateway's own health and metrics probes reach the mock too, which answers them empty.
    with respx.mock(assert_all_mocked=False) as mock:
        mock.post("http://llama.test/v1/chat/completions").mock(
            return_value=httpx.Response(
                400,
                json={
                    "error": {
                        "code": 400,
                        "message": "the request exceeds the available context size, try increasing it",
                        "type": "exceed_context_size_error",
                    }
                },
            )
        )
        async with gateway_harness(tmp_path, overrides=overrides) as h:
            resp = await h.client.post("/v1/chat/completions", json=ask("hello"))
            assert resp.status_code == 400, resp.text
            assert resp.json()["error"]["code"] == "context_length_exceeded"
