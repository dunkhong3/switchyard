from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest

from support.requests import request, user
from switchyard.core.config import EscalationConfig
from switchyard.core.types import (
    CanonicalRequest,
    CanonicalResponse,
    GenerationParams,
    Message,
    ResponseFormat,
    TextPart,
    TokenLogprob,
    ToolCall,
    ToolResultPart,
    ToolSpec,
    TopLogprob,
    Usage,
)
from switchyard.execution import verifiers as v

SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}


def answer(
    text: str = "", calls: list[ToolCall] | None = None, lps: list[float] | None = None
) -> CanonicalResponse:
    return CanonicalResponse(
        id="r",
        model="m",
        backend_id="b",
        message=Message(
            role="assistant", parts=[TextPart(text=text)] if text else [], tool_calls=calls or []
        ),
        finish_reason="stop",
        usage=Usage(input_tokens=1, output_tokens=1),
        logprobs=[
            TokenLogprob(token=t, logprob=lp, top=[TopLogprob(token=t, logprob=lp)])
            for t, lp in zip(["yes", "b", "c"], lps or [], strict=False)
        ]
        or None,
        created=int(datetime(2026, 1, 1, tzinfo=UTC).timestamp()),
    )


def schema_request() -> CanonicalRequest:
    fmt = ResponseFormat(type="json_schema", json_schema=SCHEMA, strict=True)
    return request(params=GenerationParams(response_format=fmt))


def test_schema_checks_parse_and_shape() -> None:
    req = schema_request()
    assert v.schema(req, answer('{"a": 1}')) == v.Signal("schema", 1.0, True)
    assert v.schema(req, answer('```json\n{"a": 2}\n```')).passed is True  # type: ignore[union-attr]
    assert v.schema(req, answer('{"a": "x"}')).passed is False  # type: ignore[union-attr]
    assert v.schema(req, answer('{"a": 1')).passed is False  # type: ignore[union-attr]
    assert v.schema(request(), answer("hi")) is None


def test_tool_calls_must_exist_and_fit_their_schema() -> None:
    req = request(user("x"), tools=[ToolSpec(name="f", parameters=SCHEMA)])
    good = answer(calls=[ToolCall(id="1", name="f", arguments='{"a": 3}')])
    assert v.tool_call(req, good).passed is True  # type: ignore[union-attr]
    invented = v.tool_call(req, answer(calls=[ToolCall(id="1", name="g", arguments="{}")]))
    assert invented is not None
    assert invented.details["error"] == "unknown_tool"
    wrong = v.tool_call(req, answer(calls=[ToolCall(id="1", name="f", arguments='{"a": "no"}')]))
    assert wrong.passed is False  # type: ignore[union-attr]
    broken = v.tool_call(req, answer(calls=[ToolCall(id="1", name="f", arguments="[1, 2")]))
    assert broken.details["error"] == "unparseable_arguments"  # type: ignore[union-attr]
    assert v.tool_call(req, answer("text only")) is None
    assert v.tool_call(request(), good) is None


def test_logprob_probability_from_calibration_or_default() -> None:
    default = v.LogprobCalibration()
    assert default.probability("m", "qa", 0.0) > 0.9
    assert default.probability("m", "qa", -1.2) < 0.05
    fitted = v.LogprobCalibration({"m/qa": ([-1.0, -0.1], [0.0, 1.0])})
    assert fitted.probability("m", "qa", -0.55) == pytest.approx(0.5)
    assert fitted.probability("m", "qa", -5) == 0.0
    assert fitted.probability("m", "qa", 0.0) == 1.0
    assert v.LogprobCalibration.from_json(fitted.to_json()).maps == fitted.maps
    signal = v.logprob(answer("a b", lps=[-0.1, -0.3]), "m", "qa", fitted)
    assert signal is not None
    assert signal.details == {"mean": -0.2, "min": -0.3}
    assert v.logprob(answer("a"), "m", "qa", fitted) is None


def test_combine_lets_a_hard_failure_win() -> None:
    assert v.combine([]) == 1.0
    assert v.combine([v.Signal("schema", 1.0, True), v.Signal("logprob", 0.6)]) == pytest.approx(
        0.6
    )
    assert v.combine([v.Signal("schema", 0.0, False), v.Signal("logprob", 0.99)]) == 0.0
    assert v.combine(
        [v.Signal("logprob", 0.2), v.Signal("self_consistency", 1.0)], {"logprob": 3.0}
    ) == pytest.approx(0.4)


async def test_sampling_and_verifier_model_checks() -> None:
    replies = iter(["Paris", "paris.", "Lyon"])

    async def ask(req: CanonicalRequest) -> CanonicalResponse:
        assert req.params.temperature == pytest.approx(0.7)
        return answer(next(replies))

    agree = await v.self_consistency(request(user("capital?")), ask)
    assert agree.score == pytest.approx(2 / 3)

    async def judge(req: CanonicalRequest) -> CanonicalResponse:
        assert "Is this answer correct" in req.messages[0].text()
        return answer("yes", lps=[-0.1])

    verdict = await v.verifier_model(request(user("2+2?")), answer("4"), judge)
    assert verdict.score == pytest.approx(np.exp(-0.1))

    async def plain(req: CanonicalRequest) -> CanonicalResponse:
        return answer("No, it is wrong")

    assert (await v.verifier_model(request(user("q")), answer("a"), plain)).score == 0.0


def test_unit_tests_only_run_with_tests_and_docker(monkeypatch: pytest.MonkeyPatch) -> None:
    assert v.unit_tests(request(), answer("x")) is None
    monkeypatch.setattr(v, "docker_missing", lambda: "Docker is not installed")
    with_tests = request(metadata={"eval_tests": "assert True"})
    signal = v.unit_tests(with_tests, answer("x"))
    assert signal is not None
    assert signal.details == {"skipped": "Docker is not installed"}


def test_the_trouble_verifier_fails_a_struggling_step_and_passes_a_calm_one() -> None:
    lookup = ToolSpec(name="lookup", parameters={"type": "object"})

    def step(*messages: Message) -> CanonicalRequest:
        return request(user("Refund order 3001."), *messages, tools=[lookup])

    def called(arguments: str) -> Message:
        return Message(
            role="assistant", tool_calls=[ToolCall(id="c1", name="lookup", arguments=arguments)]
        )

    def result(text: str) -> Message:
        part = ToolResultPart(tool_call_id="c1", content=[TextPart(text=text)])
        return Message(role="tool", parts=[part])

    cfg = EscalationConfig()
    calm = step(called('{"order": 1}'), result('{"ok": true}'))
    fresh = answer(calls=[ToolCall(id="c2", name="lookup", arguments='{"order": 2}')])
    assert v.trouble(calm, fresh, cfg) == v.Signal("trouble", 1.0, True)
    again = answer(calls=[ToolCall(id="c2", name="lookup", arguments='{"order": 1}')])
    assert v.trouble(calm, again, cfg) == v.Signal(
        "trouble", 0.0, False, {"error": "repeated_call"}
    )
    failing = step(called('{"order": 1}'), result("Error: the service is down"))
    assert v.trouble(failing, fresh, cfg) == v.Signal(
        "trouble", 0.0, False, {"error": "tool_error"}
    )
    twice = EscalationConfig(repeated_calls=1)
    looping = step(called('{"order": 1}'), result("ok"), called('{"order": 1}'), result("ok"))
    found = v.trouble(looping, fresh, twice)
    assert found is not None
    assert found.details == {"error": "session_trouble", "reasons": ["repeated_calls 1/1"]}
    assert v.trouble(request(user("hi")), fresh, cfg) is None
    assert v.combine([v.Signal("tool_call", 1.0, True), found]) == 0.0
