"""Judge audits of live answers (M15, design section 14.8)."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from support.gateway import GatewayHarness, gateway_harness
from switchyard.core.types import (
    CanonicalRequest,
    CanonicalResponse,
    Message,
    SystemBlock,
    TextPart,
    ToolCall,
    ToolResultPart,
    ToolSpec,
    Usage,
)
from switchyard.execution import audits
from switchyard.execution.gateway import Gateway

ASK = {"model": "fake/small", "messages": [{"role": "user", "content": "Name a colour."}]}


def labels(h: GatewayHarness) -> list[tuple[Any, ...]]:
    path = str(h.gateway.config.storage.db_url).split("///", 1)[1]
    conn = sqlite3.connect(path)
    try:
        return list(conn.execute("SELECT request_id, source, label, score, reason FROM feedback"))
    finally:
        conn.close()


async def settle(h: GatewayHarness) -> None:
    for _ in range(3):
        if h.gateway.background:
            await asyncio.gather(*h.gateway.background, return_exceptions=True)
        await asyncio.sleep(0)


def judge_says(reply: str, cost_nusd: int = 1_000) -> Any:
    prompts: list[str] = []

    async def ask(gw: Gateway, prompt: str) -> tuple[str, int]:
        prompts.append(prompt)
        return reply, cost_nusd

    ask.prompts = prompts  # type: ignore[attr-defined]
    return ask


async def test_a_sampled_answer_gets_the_judges_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ask = judge_says("Clear and correct. [[8]]")
    monkeypatch.setattr(audits, "ask_judge", ask)
    async with gateway_harness(tmp_path, overrides={"evals": {"judge_audit_rate": 1.0}}) as h:
        sent = await h.client.post("/v1/chat/completions", json=ASK)
        await settle(h)
        request_id = sent.headers["x-switchyard-request-id"]
        assert labels(h) == [(request_id, "judge", "accept", 0.8, "rubric_v3")]
        assert "Name a colour." in ask.prompts[0]
        assert h.gateway.audit_budget.spent_nusd == 1_000


async def test_private_traffic_is_never_audited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(audits, "ask_judge", judge_says("[[2]]"))
    overrides = {
        "evals": {"judge_audit_rate": 1.0},
        "apps": {"default": {"sensitivity": "private"}},
    }
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        assert (await h.client.post("/v1/chat/completions", json=ASK)).status_code == 200
        await settle(h)
        assert labels(h) == []


async def test_audits_stop_at_the_daily_cap_and_skip_a_reply_without_a_grade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(audits, "ask_judge", judge_says("No grade here.", cost_nusd=10**9))
    overrides = {"evals": {"judge_audit_rate": 1.0, "judge_audit_daily_usd": 0.5}}
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        for i in range(3):
            body = {**ASK, "messages": [{"role": "user", "content": f"Colour {i}."}]}
            await h.client.post("/v1/chat/completions", json=body)
            await settle(h)
        # The first audit spent a dollar against a cap of fifty cents, so no other ran.
        assert h.gateway.audit_budget.spent_nusd == 10**9
        assert labels(h) == []


def test_sampling_is_fixed_by_the_request_and_follows_the_rate() -> None:
    ids = [f"req-{i}" for i in range(4_000)]
    chosen = [i for i in ids if audits.sampled(i, 1234, 0.02)]
    assert 0.01 < len(chosen) / len(ids) < 0.03
    assert chosen == [i for i in ids if audits.sampled(i, 1234, 0.02)]
    assert not any(audits.sampled(i, 1234, 0.0) for i in ids)
    assert [audits.label_for(g) for g in (1, 4, 5, 6, 7, 10)] == [
        "reject",
        "reject",
        "partial",
        "partial",
        "accept",
        "accept",
    ]


async def test_the_eval_apps_answers_are_never_audited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: an eval's answers were sampled like any others, which made paid
    # judge calls outside the spend guard that every eval call goes through.
    monkeypatch.setattr(audits, "ask_judge", judge_says("[[9]]"))
    async with gateway_harness(tmp_path, overrides={"evals": {"judge_audit_rate": 1.0}}) as h:
        sent = await h.client.post(
            "/v1/chat/completions", json=ASK, headers={"x-switchyard-app": "eval"}
        )
        assert sent.status_code == 200
        await settle(h)
        assert labels(h) == []
        assert h.gateway.audit_budget.spent_nusd == 0


async def test_the_judge_asks_for_no_thinking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: the judge's request said nothing about thinking, so Claude Sonnet 5.5, which
    # thinks by default, spent all 200 of its tokens thinking and every audit had no grade.
    seen: list[CanonicalRequest] = []

    async def plan(ctx: Any, targets: Any, attempt: Any) -> tuple[CanonicalResponse, Any]:
        seen.append(ctx.req)
        answer = Message(role="assistant", parts=[TextPart(text="Fine.\n[[8]]")])
        usage = Usage(input_tokens=10, output_tokens=3)
        reply = CanonicalResponse(
            id="r",
            model="fake/large",
            backend_id="b",
            message=answer,
            finish_reason="stop",
            usage=usage,
        )
        return reply, targets[0]

    monkeypatch.setattr(audits, "run_plan", plan)
    async with gateway_harness(tmp_path) as h:
        text, _ = await audits.ask_judge(h.gateway, "Grade this.")
    assert text.endswith("[[8]]")
    reasoning = seen[0].params.reasoning
    assert reasoning is not None
    assert reasoning.kind == "disabled"
    # With thinking off it explains before it grades, which took more than 200 tokens.
    assert seen[0].params.max_output_tokens == audits.JUDGE_MAX_OUTPUT_TOKENS == 1024


async def test_the_judge_reads_the_steps_instructions_and_tool_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: the judge read only the last user message, so it graded an agent's step
    # without the instructions it followed or what its tools returned, which a review of 150
    # answers found behind all 16 of its disagreements with the judge.
    ask = judge_says("It reports what the tool returned. [[9]]")
    stored: list[dict[str, Any]] = []

    async def keep(_gw: Gateway, **row: Any) -> dict[str, Any]:
        stored.append(row)
        return row

    monkeypatch.setattr(audits, "record", keep)
    call = ToolCall(id="c1", name="get_service", arguments='{"service": "quotes"}')
    result = ToolResultPart(tool_call_id="c1", content=[TextPart(text='{"replicas": 2}')])
    req = CanonicalRequest(
        request_id="step-1",
        received_at=datetime.now(UTC),
        app="default",
        key_id="k",
        inbound="openai_chat",
        requested_model="fake/small",
        system=[SystemBlock(parts=[TextPart(text="Report the count the tool returned.")])],
        messages=[
            Message(role="user", parts=[TextPart(text="Read quotes again.")]),
            Message(role="assistant", tool_calls=[call]),
            Message(role="tool", parts=[result]),
        ],
        tools=[ToolSpec(name="get_service", description="Read a service's settings.")],
    )
    answer = Message(role="assistant", parts=[TextPart(text='{"replicas": 2}')])
    response = CanonicalResponse(
        id="r",
        model="fake/small",
        backend_id="b",
        message=answer,
        finish_reason="stop",
        usage=Usage(input_tokens=10, output_tokens=3),
    )
    async with gateway_harness(tmp_path) as h:
        await audits.audit(h.gateway, req, response, ask=ask)
    prompt = ask.prompts[0]
    assert "Instructions\nReport the count the tool returned." in prompt
    assert 'Calls get_service with {"service": "quotes"}' in prompt
    assert 'Result of get_service\n{"replicas": 2}' in prompt
    # The default rubric, 'rubric_v3', also reads the tools the request offered.
    assert "Tools\nget_service: Read a service's settings." in prompt
    assert stored[0]["reason"] == "rubric_v3"
