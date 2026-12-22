"""Trouble signals and escalations of agent sessions (design section 7.11, M28)."""

from __future__ import annotations

import json

import pytest

from support.requests import request, user
from support.routing import candidate, decision_input, router
from switchyard.core.config import CascadeStepConfig, EscalationConfig, PolicyConfig
from switchyard.core.snapshot import Snapshot
from switchyard.core.types import (
    CanonicalRequest,
    Message,
    TextPart,
    ToolCall,
    ToolResultPart,
    ToolSpec,
)
from switchyard.routing.constraints import Candidate
from switchyard.routing.escalation import (
    Escalation,
    Trouble,
    checker,
    latest_tool_errors,
    reasons,
    repeats_earlier_call,
    reports_error,
    trouble,
)

SNAP = Snapshot(taken_at="2026-11-30T00:00:00Z", lambda_=40.0, mu=0.5)
LOOKUP = ToolSpec(
    name="lookup",
    parameters={
        "type": "object",
        "properties": {"order": {"type": "integer"}},
        "required": ["order"],
    },
)


def called(*calls: tuple[str, str, str]) -> Message:
    return Message(
        role="assistant",
        tool_calls=[ToolCall(id=i, name=n, arguments=a) for i, n, a in calls],
    )


def result(call_id: str, text: str, *, is_error: bool = False) -> Message:
    part = ToolResultPart(tool_call_id=call_id, content=[TextPart(text=text)], is_error=is_error)
    return Message(role="tool", parts=[part])


def session(*messages: Message) -> CanonicalRequest:
    return request(user("Refund order 3001."), *messages, tools=[LOOKUP])


@pytest.mark.parametrize(
    ("text", "failed"),
    [
        ('{"error": "the carrier\'s tracking service timed out, so try again"}', True),
        ('{"errors": ["bad id"]}', True),
        ('{"status": "timeout"}', True),
        ('{"status": "shipped", "error": null}', False),
        ('{"order": 3001, "status": "delivered"}', False),
        ("Error: no such order", True),
        ("The request timed out after 30 s.", True),
        ("A long manual " + "word " * 100 + "that mentions an error far from its start", False),
        ("[1, 2, 3]", False),
        # Only an object's own fields count, and one cut short is read as plain text.
        ('{"timeout": 30, "retries": 2}', False),
        ('{"note": "Error handling is described in section 4"}', False),
        ('{"status": "failed", "order": ', False),
        ('{"error": "the request timed out", "order": ', True),
    ],
)
def test_a_tool_result_reports_an_error_only_when_it_says_so(text: str, failed: bool) -> None:
    assert reports_error(text) is failed


def test_trouble_counts_errors_invalid_and_repeated_calls_and_steps() -> None:
    req = session(
        called(("c1", "lookup", '{"order": 3001}')),
        result("c1", '{"error": "timed out"}'),
        called(("c2", "lookup", '{"order": 3001}'), ("c3", "lookup", '{"order": "x"}')),
        result("c2", "fine"),
        result("c3", "Bad", is_error=True),
        called(("c4", "missing_tool", "{}"), ("c5", "lookup", "{not json")),
    )
    found = trouble(req, retries=1)
    assert found == Trouble(tool_errors=2, invalid_calls=3, repeated_calls=1, retries=1, steps=3)
    assert found.minus({"tool_errors": 2, "steps": 1}) == Trouble(0, 3, 1, 1, 2)


def test_a_tool_whose_schema_is_broken_says_nothing_about_the_model() -> None:
    # Regression: a client's tool with a schema that is not valid JSON Schema made each of its
    # calls count as invalid, so the first one moved the session to the strong model.
    broken = ToolSpec(name="lookup", parameters={"type": "nonsense"})
    made = called(("c1", "lookup", '{"order": 1}'), ("c2", "gone", "{}"))
    req = request(user("Hi"), made, result("c1", "ok"), result("c2", "ok"), tools=[broken])
    assert trouble(req).invalid_calls == 1


def test_each_tool_s_schema_is_compiled_once_however_long_the_session() -> None:
    # Regression: every earlier call was validated from scratch on every step, which held the
    # event loop for 74 ms at 500 steps, where routing a request adds about one.
    schema = {"type": "object", "properties": {"once": {"type": "integer"}}}
    tool = ToolSpec(name="lookup", parameters=schema)
    steps: list[Message] = []
    for k in range(200):
        steps += [called((f"c{k}", "lookup", f'{{"once": {k}}}')), result(f"c{k}", "fine")]
    before = checker.cache_info().misses
    for upto in (100, 200):
        req = request(user("Hi"), *steps[: 2 * upto], tools=[tool])
        assert trouble(req) == Trouble(steps=upto)
    assert checker.cache_info().misses == before + 1


def test_only_the_newest_tool_results_count_as_latest() -> None:
    earlier = session(called(("c1", "lookup", '{"order": 1}')), result("c1", "Error: down"))
    assert latest_tool_errors(earlier) == 1
    later = session(
        called(("c1", "lookup", '{"order": 1}')),
        result("c1", "Error: down"),
        called(("c2", "lookup", '{"order": 1}')),
        result("c2", '{"status": "delivered"}'),
    )
    assert latest_tool_errors(later) == 0


def test_a_signal_escalates_once_it_reaches_its_threshold_and_never_when_unset() -> None:
    cfg = EscalationConfig(tool_errors=2, invalid_calls=None, repeated_calls=2, retries=None)
    assert reasons(Trouble(tool_errors=1, invalid_calls=5, retries=9), cfg) == []
    assert reasons(Trouble(tool_errors=2, repeated_calls=3), cfg) == [
        "tool_errors 2/2",
        "repeated_calls 3/2",
    ]
    long = EscalationConfig(expected_steps=10, steps_factor=1.5)
    assert reasons(Trouble(steps=15), long) == []
    assert reasons(Trouble(steps=16), long) == ["steps 16/15"]
    assert reasons(Trouble(steps=16), long, expected_steps=20) == []


def test_an_answer_that_repeats_an_earlier_call_is_spotted_whatever_its_key_order() -> None:
    req = session(called(("c1", "lookup", '{"order": 3001, "note": "a"}')), result("c1", "ok"))
    again = [ToolCall(id="c9", name="lookup", arguments='{"note": "a", "order": 3001}')]
    other = [ToolCall(id="c9", name="lookup", arguments='{"order": 3002}')]
    assert repeats_earlier_call(req, again)
    assert not repeats_earlier_call(req, other)


def fleet() -> list[Candidate]:
    return [
        candidate("fake/cheap", input_per_mtok=0.1, output_per_mtok=0.5, tiers=[]),
        candidate(
            "fake/strong",
            input_per_mtok=8.0,
            output_per_mtok=40.0,
            tiers=[],
            quality_prior={"default": 0.95},
        ),
    ]


def test_an_escalation_puts_the_strong_model_first_with_no_cascade() -> None:
    cands = fleet()
    cascade = PolicyConfig(
        type="cascade",
        steps=[
            CascadeStepConfig(model="fake/cheap", verifiers=["tool_call"]),
            CascadeStepConfig(model="fake/strong"),
        ],
    )
    calm = decision_input(request(user("hi")), cands, policy=cascade, policy_name="agent")
    plain = router(cands).decide(calm, SNAP)
    assert plain.steps
    found = Escalation("fake/strong", ("tool_errors 2/2",), Trouble(tool_errors=2))
    struggling = decision_input(
        request(user("hi")), cands, policy=cascade, policy_name="agent", escalation=found
    )
    decision = router(cands).decide(struggling, SNAP)
    assert decision.model == "fake/strong"
    assert decision.fallbacks == ("fake/cheap",)
    assert not decision.steps
    trace = decision.trace
    assert trace["escalation"]["applied"] is True
    assert trace["escalation"]["reasons"] == ["tool_errors 2/2"]
    assert trace["escalation"]["signals"]["tool_errors"] == 2
    assert trace["reasons"] == ["escalated"]
    assert decision.trace_hash != plain.trace_hash


def test_with_no_strong_model_named_it_moves_to_the_best_and_a_blocked_one_routes_as_usual() -> (
    None
):
    cands = fleet()
    unnamed = Escalation(None, ("retries 2/2",), Trouble(retries=2))
    inp = decision_input(request(user("hi")), cands, escalation=unnamed)
    assert router(cands).decide(inp, SNAP).model == "fake/strong"
    gone = Escalation("fake/absent", ("retries 2/2",), Trouble(retries=2))
    blocked = router(cands).decide(
        decision_input(request(user("hi")), cands, escalation=gone), SNAP
    )
    assert blocked.trace["escalation"]["applied"] is False
    assert blocked.trace["escalation"]["blocked"] == "not_a_candidate"
    assert "escalated" not in blocked.trace["reasons"]


def test_the_trace_of_an_escalation_is_plain_json() -> None:
    found = Escalation("fake/strong", ("steps 41/40",), Trouble(steps=41), held=True)
    assert json.loads(json.dumps(found.as_trace()))["held"] is True
