"""Judging a replayed final answer of long-horizon-agents by its step's own rules (M23)."""

from __future__ import annotations

import json
from typing import Any

from switchyard.bench.lha_verify import check, final_answer, is_final
from switchyard.bench.replay import SessionResult, summarize

FACT_CFG = {"id": "f-cfg", "subject": "service:quotes@host-9", "key": "config.replicas", "value": 4}
FACT_REG = {"id": "f-reg", "subject": "registry:quotes", "key": "replicas", "value": 2}


def body(
    kind: str, inp: dict[str, Any], facts: list[Any], results: tuple[Any, ...] = ()
) -> dict[str, Any]:
    pinned = {"task_type": kind, "input": inp}
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Follow your instructions."},
        {"role": "user", "content": json.dumps({"pinned": pinned, "facts": facts})},
    ]
    for n, (name, result) in enumerate(results):
        call = {"id": f"c{n}", "type": "function", "function": {"name": name, "arguments": "{}"}}
        messages += [
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": f"c{n}", "content": json.dumps(result)},
        ]
    return {"messages": messages}


def final(answer: dict[str, Any]) -> dict[str, Any]:
    call = {
        "id": "f",
        "type": "function",
        "function": {"name": "final_result", "arguments": json.dumps(answer)},
    }
    return {"role": "assistant", "content": None, "tool_calls": [call]}


def test_compare_service_needs_both_counts_the_drift_and_both_fact_ids() -> None:
    step = body("compare_service", {"service": "quotes", "host": "host-9"}, [FACT_CFG, FACT_REG])
    right = {
        "service": "quotes",
        "host": "host-9",
        "expected": 2,
        "actual": 4,
        "drift": True,
        "read_fact_id": "f-cfg",
        "registry_fact_id": "f-reg",
    }
    assert check(step, final(right)) is True
    assert check(step, final({**right, "drift": False})) is False
    assert check(step, final({**right, "registry_fact_id": None})) is False
    # A plain JSON answer counts too, and any other tool call when the answer was due does not.
    assert check(step, {"role": "assistant", "content": json.dumps(right)}) is True
    other = {"id": "x", "type": "function", "function": {"name": "get_service", "arguments": "{}"}}
    assert check(step, {"role": "assistant", "tool_calls": [other]}) is False


def test_verify_drift_must_report_the_fresh_read_not_the_older_facts() -> None:
    read = {"host": "host-9", "service": "quotes", "replicas": 2, "event_id": "e-new"}
    step = body(
        "verify_drift",
        {"service": "quotes", "host": "host-9"},
        [FACT_CFG],
        (("get_service", read),),
    )
    answer = {"service": "quotes", "host": "host-9", "replicas": 2, "event_id": "e-new"}
    assert check(step, final(answer)) is True
    assert check(step, final({**answer, "replicas": 4})) is False


def test_discover_host_must_report_every_read_with_its_event_id() -> None:
    host = {"host": "host-3", "services": ["wiki"], "documents": ["runbook.md"], "event_id": "e-h"}
    service = {"host": "host-3", "service": "wiki", "replicas": 5, "event_id": "e-s"}
    page = {
        "host": "host-3",
        "name": "runbook.md",
        "page": 0,
        "pages": 1,
        "content": "# Runbook for host-3, then check host-9",
        "event_id": "e-d",
    }
    step = body(
        "discover_host",
        {"host": "host-3"},
        [],
        (("get_host", host), ("get_service", service), ("fetch_document", page)),
    )
    answer = {
        "host": "host-3",
        "host_event_id": "e-h",
        "services": [{"service": "wiki", "replicas": 5, "event_id": "e-s"}],
        "documents": [
            {"name": "runbook.md", "page": 0, "pages": 1, "mentions": ["host-9"], "event_id": "e-d"}
        ],
    }
    assert check(step, final(answer)) is True
    assert check(step, final({**answer, "services": []})) is False
    wrong_page = [{**answer["documents"][0], "mentions": ["host-7"]}]
    assert check(step, final({**answer, "documents": wrong_page})) is False
    pointered = body("discover_host", {"host": "host-3"}, [], (("fetch_pointer", host),))
    assert check(pointered, final(answer)) is None


def test_write_report_lists_exactly_the_verified_drift_facts() -> None:
    verified = {
        "id": "f-v",
        "subject": "service:quotes@host-9",
        "key": "drift.replicas",
        "value": {"expected": 2, "actual": 4},
        "status": "verified",
    }
    inferred = {**verified, "id": "f-i", "status": "inferred"}
    step = body("write_report", {"partial": False}, [verified, inferred])
    finding = {"service": "quotes", "host": "host-9", "expected": 2, "actual": 4, "fact_id": "f-v"}
    assert check(step, final({"findings": [finding], "summary": "One drift."})) is True
    assert check(step, final({"findings": [], "summary": "None."})) is False
    empty = body("write_report", {"partial": True}, [inferred])
    assert check(empty, final({"findings": [], "summary": "Nothing was verified."})) is True


def test_a_step_no_program_can_judge_is_left_out() -> None:
    assert check({"messages": [{"role": "user", "content": "Reply with ready"}]}, final({})) is None
    assert check(body("plan_audit", {}, []), final({})) is None
    assert is_final([{"name": "final_result", "arguments": {}}])
    assert not is_final([{"name": "get_host", "arguments": {}}])
    assert final_answer({"tool_calls": [final({"a": 1})["tool_calls"][0]] * 2}) is None


def test_the_summary_reports_the_outcome_beside_agreement() -> None:
    results = [
        SessionResult("s1", "k", steps=3, scored=2, agreed=2, checked=1, verified=1, cost_usd=0.02),
        SessionResult("s2", "k", steps=2, scored=1, agreed=0, checked=1, verified=0, cost_usd=0.02),
    ]
    found = summarize(results)
    assert (found["checked"], found["verified"]) == (2, 1)
    assert found["outcome_rate"]["value"] == 0.5
    assert found["agreement_rate"]["value"] == 2 / 3
    assert found["cost_per_verified_usd"] == 0.04
    assert found["by_kind"]["k"]["checked"] == 2
