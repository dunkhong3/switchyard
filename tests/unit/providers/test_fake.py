from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from switchyard.core.clock import ManualClock
from switchyard.core.errors import Overloaded, RateLimited, StreamInterrupted, UpstreamServerError
from switchyard.core.types import (
    CanonicalRequest,
    Finish,
    GenerationParams,
    Message,
    ReasoningConfig,
    ResponseFormat,
    RoutingControls,
    StreamStart,
    TextDelta,
    TextPart,
    ToolCall,
    ToolCallDelta,
    ToolChoice,
    ToolResultPart,
    ToolSpec,
    UsageEvent,
)
from switchyard.providers.fake.answers import (
    decide,
    infer_task,
    perturb_json,
    perturb_text,
    schema_instance,
)
from switchyard.providers.fake.engine import FakeEngine, _erfinv
from switchyard.providers.fake.profile import FakeModelProfile, FakeProfile, load_profile

ROOT = Path(__file__).resolve().parents[3]
PROFILE = load_profile(ROOT / "tests/fixtures/fake_profiles/fast.yaml")
T0 = datetime(2026, 1, 1, tzinfo=UTC)
TOOLS = [
    ToolSpec(
        name="get_weather",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    ),
    ToolSpec(
        name="get_time",
        parameters={"type": "object", "properties": {"tz": {"type": "string", "enum": ["UTC"]}}},
    ),
]


def req(text: str = "hello", **kw: Any) -> CanonicalRequest:
    return CanonicalRequest(
        request_id=kw.pop("request_id", "r1"),
        received_at=T0,
        app="eval",
        key_id="k",
        inbound="openai_chat",
        requested_model="fake/small",
        messages=kw.pop("messages", [Message(role="user", parts=[TextPart(text=text)])]),
        **kw,
    )


def small() -> FakeModelProfile:
    return PROFILE.models["fake/small"]


def test_planted_skill_rates_hold_over_many_items() -> None:
    hits = {"extract": 0, "reason": 0}
    n = 2000
    for task in hits:
        for i in range(n):
            meta = {"eval_item_id": f"{task}-{i}", "eval_task": task, "eval_gold": "Answer: 42"}
            hits[task] += decide(req(), "fake/small", small(), meta, seed=1).correct is True
    assert abs(hits["extract"] / n - 0.92) < 0.03
    assert abs(hits["reason"] / n - 0.35) < 0.04


def test_answers_are_deterministic_and_wrong_answers_differ() -> None:
    meta = {"eval_item_id": "x", "eval_task": "reason", "eval_gold": "Answer: 42"}
    a = decide(req(), "fake/small", small(), meta, seed=3)
    b = decide(req(), "fake/small", small(), meta, seed=3)
    assert a == b
    wrong = [
        decide(req(), "fake/small", small(), {**meta, "eval_item_id": str(i)}, seed=3)
        for i in range(50)
    ]
    assert any(w.correct is False and w.text != "Answer: 42" for w in wrong)
    assert all(w.text == "Answer: 42" for w in wrong if w.correct)


def test_json_answers_validate_and_break_at_the_error_rate() -> None:
    fmt = ResponseFormat(
        type="json_schema",
        schema={
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
            "required": ["a", "b"],
        },
    )
    params = GenerationParams(response_format=fmt)
    broken = 0
    for i in range(400):
        ans = decide(
            req(params=params, request_id=str(i)),
            "fake/small",
            small(),
            {"eval_item_id": str(i)},
            seed=1,
        )
        try:
            value = json.loads(ans.text)
            assert set(value) == {"a", "b"}
        except json.JSONDecodeError:
            broken += 1
    assert 0 < broken < 30
    gold = decide(
        req(params=params),
        "fake/large",
        PROFILE.models["fake/large"],
        {"eval_item_id": "g", "eval_task": "extract", "eval_gold": '{"a": 1, "b": "x"}'},
        seed=1,
    )
    assert (
        json.loads(gold.text)
        in ({"a": 1, "b": "x"}, perturb_json({"a": 1, "b": "x"}, __import__("random").Random(0)))
        or gold.correct is False
    )


def test_tool_calls_pick_named_tools_and_respect_parallel_and_choice() -> None:
    ans = decide(
        req("please get_weather and get_time", tools=TOOLS), "fake/small", small(), {}, seed=1
    )
    assert [c.name for c in ans.tool_calls] == ["get_weather", "get_time"]
    assert ans.finish_reason == "tool_calls"
    assert json.loads(ans.tool_calls[0].arguments) == {"city": "value"}
    single = decide(
        req(
            "get_weather and get_time",
            tools=TOOLS,
            params=GenerationParams(parallel_tool_calls=False),
        ),
        "fake/small",
        small(),
        {},
        seed=1,
    )
    assert len(single.tool_calls) == 1
    named = decide(
        req(
            "x",
            tools=TOOLS,
            params=GenerationParams(tool_choice=ToolChoice(mode="tool", name="get_time")),
        ),
        "fake/small",
        small(),
        {},
        seed=1,
    )
    assert [c.name for c in named.tool_calls] == ["get_time"]
    none = decide(
        req(
            "get_weather", tools=TOOLS, params=GenerationParams(tool_choice=ToolChoice(mode="none"))
        ),
        "fake/small",
        small(),
        {},
        seed=1,
    )
    assert none.tool_calls == []
    history = [
        Message(role="user", parts=[TextPart(text="get_weather")]),
        Message(
            role="assistant", tool_calls=[ToolCall(id="c", name="get_weather", arguments="{}")]
        ),
        Message(
            role="tool", parts=[ToolResultPart(tool_call_id="c", content=[TextPart(text="sunny")])]
        ),
    ]
    after = decide(req(messages=history, tools=TOOLS), "fake/small", small(), {}, seed=1)
    assert after.tool_calls == []
    assert after.text.startswith("Based on the tool results")


def test_gold_tool_calls_are_followed_or_broken() -> None:
    gold = json.dumps({"name": "get_weather", "arguments": {"city": "Paris"}})
    outcomes = [
        decide(
            req(tools=TOOLS),
            "fake/small",
            small(),
            {"eval_item_id": str(i), "eval_task": "tool_step", "eval_gold": gold},
            seed=2,
        )
        for i in range(60)
    ]
    right = [o for o in outcomes if o.correct]
    assert right
    assert all(json.loads(o.tool_calls[0].arguments) == {"city": "Paris"} for o in right)
    assert any(not o.correct for o in outcomes)


def test_judge_mode_follows_accuracy_and_bias() -> None:
    prof = FakeModelProfile(judge={"accuracy": 1.0, "first_position_bias": 0.0})
    assert all(
        decide(
            req(),
            "j",
            prof,
            {"eval_item_id": str(i), "eval_task": "judge", "eval_gold": "B"},
            seed=1,
        ).text
        == "B"
        for i in range(20)
    )
    biased = FakeModelProfile(judge={"accuracy": 0.0, "first_position_bias": 1.0})
    assert (
        decide(
            req(),
            "j",
            biased,
            {"eval_item_id": "1", "eval_task": "judge", "eval_gold": "B"},
            seed=1,
        ).text
        == "A"
    )
    wrong = FakeModelProfile(judge={"accuracy": 0.0, "first_position_bias": 0.0})
    assert (
        decide(
            req(), "j", wrong, {"eval_item_id": "1", "eval_task": "judge", "eval_gold": "B"}, seed=1
        ).text
        == "A"
    )


def test_stop_limit_reasoning_and_logprobs() -> None:
    params = GenerationParams(
        stop=["the"], logprobs_requested=True, reasoning=ReasoningConfig(effort="low")
    )
    ans = decide(req(params=params), "fake/large", PROFILE.models["fake/large"], {}, seed=1)
    assert "the" not in ans.text
    assert ans.stop_sequence == "the"
    assert ans.reasoning
    assert ans.signature
    assert ans.signature.startswith("fakesig_")
    assert ans.logprobs
    capped = decide(req(), "fake/small", small(), {}, seed=1, max_output_tokens=3)
    assert capped.finish_reason == "length"
    assert len(capped.text) <= 12
    right = decide(
        req(params=GenerationParams(logprobs_requested=True)),
        "fake/large",
        PROFILE.models["fake/large"],
        {"eval_item_id": "a", "eval_task": "chat", "eval_gold": "yes"},
        seed=1,
    )
    assert right.logprobs is not None


def test_helpers() -> None:
    import random

    rng = random.Random(0)
    assert schema_instance({"type": ["null", "integer"], "minimum": 3}, rng) == 3
    assert schema_instance({"anyOf": [{"type": "boolean"}]}, rng) is True
    assert schema_instance({"type": "array", "items": {"type": "number", "minimum": 1.5}}, rng) == [
        1.5
    ]
    assert schema_instance({"const": 5}, rng) == 5
    assert schema_instance({"type": "null"}, rng) is None
    assert perturb_text("B", rng, ["A", "B", "C"]) in ("A", "C")
    assert perturb_text("no digits", rng, []) == "I am not sure about this one."
    assert perturb_text("total 1.50", rng, []) != "total 1.50"
    assert perturb_json([{"a": True}], rng) == [{"a": False}]
    assert perturb_json(3, rng) == 4
    assert perturb_json("s", rng) == "s?"
    assert perturb_json(None, rng) is None
    assert infer_task(req(controls=RoutingControls(task="code"))) == "code"
    assert (
        infer_task(req(params=GenerationParams(response_format=ResponseFormat(type="json_object"))))
        == "extract"
    )
    assert abs(_erfinv(0.5) - 0.4769362762) < 1e-6


async def test_engine_complete_and_stream_report_usage() -> None:
    engine = FakeEngine(PROFILE, clock=ManualClock())
    resp = await engine.complete(req(), "fake/small", {})
    assert resp.usage.input_tokens > 0
    assert resp.usage.output_tokens > 0
    events = [e async for e in engine.stream(req(request_id="r2", tools=TOOLS), "fake/small", {})]
    assert isinstance(events[0], StreamStart)
    assert any(isinstance(e, ToolCallDelta) for e in events)
    assert isinstance(events[-2], Finish)
    assert isinstance(events[-1], UsageEvent)
    again = await engine.complete(req(), "small", {})
    assert again.usage.cached_input_tokens == 0
    longer = req(
        messages=[
            Message(role="user", parts=[TextPart(text="hello")]),
            Message(role="assistant", parts=[TextPart(text="hi")]),
            Message(role="user", parts=[TextPart(text="more")]),
        ]
    )
    cached = await engine.complete(longer, "fake/small", {})
    assert cached.usage.cached_input_tokens > 0
    with pytest.raises(UpstreamServerError):
        engine.model("fake/none")


def _profile(**failures: float) -> FakeProfile:
    return FakeProfile(models={"fake/small": FakeModelProfile(failures=failures)}, time_scale=0.0)


async def test_engine_failure_injection() -> None:
    with pytest.raises(UpstreamServerError):
        await FakeEngine(_profile(error_rate=1.0)).complete(req(), "fake/small")
    with pytest.raises(RateLimited) as info:
        await FakeEngine(_profile(rate_limit_rate=1.0)).complete(req(), "fake/small")
    assert info.value.retry_after_s == 1.0
    with pytest.raises(UpstreamServerError):
        await FakeEngine(_profile(midstream_drop_rate=1.0)).complete(req(), "fake/small")
    with pytest.raises(StreamInterrupted):
        _ = [
            e
            async for e in FakeEngine(_profile(midstream_drop_rate=1.0)).stream(req(), "fake/small")
        ]
    clock = ManualClock()
    hang = FakeEngine(_profile(timeout_rate=1.0), clock=clock)
    await hang.complete(req(), "fake/small")
    assert clock.sleeps
    assert clock.sleeps[0] == 3600.0


async def test_engine_sleep_wake_and_kv() -> None:
    engine = FakeEngine(PROFILE, clock=ManualClock())
    await engine.sleep_model("fake/small")
    with pytest.raises(Overloaded):
        await engine.complete(req(), "fake/small")
    await engine.wake_model()
    assert (await engine.complete(req(), "fake/small")).usage.output_tokens > 0
    assert engine.kv_usage("fake/small") == 0.0


async def test_engine_queue_respects_max_num_seqs() -> None:
    profile = FakeProfile(
        models={
            "fake/small": FakeModelProfile(
                capacity={"max_num_seqs": 1}, latency={"ttft_ms_base": 20, "tpot_ms": 0.1}
            )
        },
        time_scale=1.0,
    )
    engine = FakeEngine(profile)
    tasks = [
        asyncio.create_task(engine.complete(req(request_id=str(i)), "fake/small")) for i in range(3)
    ]
    await asyncio.sleep(0.005)
    state = engine.state["fake/small"]
    assert state.running == 1
    assert state.waiting == 2
    done = await asyncio.gather(*tasks)
    assert any(r.timings.queue_ms > 0 for r in done)
    assert state.running == 0
    assert any(
        isinstance(e, TextDelta) for e in [e async for e in engine.stream(req(), "fake/small")]
    )
