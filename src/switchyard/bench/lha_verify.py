"""Whether a replayed final answer of long-horizon-agents is right, judged from its own request (M23).

E6 and E7 used to score a replayed step only by whether it made the same
tool calls as the answer long-horizon-agents had accepted, which favours the
model that wrote most of those answers. A step whose accepted answer was a
final answer rather than tool calls can instead be checked against the
facts and tool results that its own request carries, by the rules its
instructions set, which is what `check` does for the four kinds of step
whose rules a program can apply. 'compare_service' must report both replica
counts, whether they differ and the ids of the two facts in its prompt,
'verify_drift' must report the count and event id of the fresh read its
tool returned, 'discover_host' must report every service and every page it
read with the event id of each read, the hosts each page mentions and, for
`registry.json`, its entries, and 'write_report' must list exactly the
verified drift facts of its prompt. A step of any other kind, or one that
read through pointers, gives None, which a replay leaves out of the score.
"""

from __future__ import annotations

import json
import re
from typing import Any

HOST = re.compile(r"host-\d+")
ENTRY = re.compile(r'"([A-Za-z0-9_.-]+)":\s*(\d+)')
FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def _json(text: Any) -> Any:
    if not isinstance(text, str):
        return None
    try:
        return json.loads(FENCE.sub("", text.strip()))
    except ValueError:
        return None


def _task(body: dict[str, Any]) -> dict[str, Any] | None:
    """The task long-horizon-agents pinned in a request's first user message, if it is one."""
    for message in body.get("messages") or []:
        if message.get("role") == "user":
            found = _json(message.get("content"))
            if isinstance(found, dict) and isinstance(found.get("pinned"), dict):
                return found
            return None
    return None


def _results(body: dict[str, Any]) -> list[tuple[str, Any]]:
    """Each tool result in the request, with the name of the tool that gave it."""
    names: dict[str, str] = {}
    out: list[tuple[str, Any]] = []
    for message in body.get("messages") or []:
        for call in message.get("tool_calls") or []:
            names[str(call.get("id"))] = str((call.get("function") or {}).get("name"))
        if message.get("role") == "tool":
            out.append(
                (names.get(str(message.get("tool_call_id")), ""), _json(message.get("content")))
            )
    return out


def _compare_service(task: dict[str, Any], answer: dict[str, Any]) -> bool | None:
    inp = task["pinned"]["input"]
    service, host = inp.get("service"), inp.get("host")
    facts = task.get("facts") or []
    cfg = [
        f
        for f in facts
        if f.get("subject") == f"service:{service}@{host}" and f.get("key") == "config.replicas"
    ]
    reg = [
        f for f in facts if f.get("subject") == f"registry:{service}" and f.get("key") == "replicas"
    ]
    if len(cfg) != 1 or len(reg) != 1:
        return None
    expected, actual = reg[0]["value"], cfg[0]["value"]
    return (
        answer.get("expected") == expected
        and answer.get("actual") == actual
        and answer.get("drift") == (expected != actual)
        and answer.get("read_fact_id") == cfg[0]["id"]
        and answer.get("registry_fact_id") == reg[0]["id"]
    )


def _verify_drift(
    task: dict[str, Any], body: dict[str, Any], answer: dict[str, Any]
) -> bool | None:
    inp = task["pinned"]["input"]
    reads = [r for name, r in _results(body) if name == "get_service" and isinstance(r, dict)]
    if len(reads) != 1:
        return None
    read = reads[0]
    return (
        answer.get("service"),
        answer.get("host"),
        answer.get("replicas"),
        answer.get("event_id"),
    ) == (
        inp.get("service"),
        inp.get("host"),
        read.get("replicas"),
        read.get("event_id"),
    )


def _discover_host(
    task: dict[str, Any], body: dict[str, Any], answer: dict[str, Any]
) -> bool | None:
    inp = task["pinned"]["input"]
    host = inp.get("host")
    results = _results(body)
    if any(name == "fetch_pointer" for name, _ in results):
        return None
    hosts = [r for name, r in results if name == "get_host" and isinstance(r, dict)]
    if not hosts:
        return None
    read_host = hosts[-1]
    if answer.get("host") != host or answer.get("host_event_id") != read_host.get("event_id"):
        return False
    services = inp.get("services") or read_host.get("services") or []
    reads = {
        r.get("service"): r for name, r in results if name == "get_service" and isinstance(r, dict)
    }
    told = {s.get("service"): s for s in answer.get("services") or [] if isinstance(s, dict)}
    if set(told) != set(services):
        return False
    for name in services:
        read = reads.get(name)
        if read is None or (told[name].get("replicas"), told[name].get("event_id")) != (
            read.get("replicas"),
            read.get("event_id"),
        ):
            return False
    pages = {
        (p.get("name"), p.get("page")): p
        for p in answer.get("documents") or []
        if isinstance(p, dict)
    }
    for doc in inp.get("documents") or read_host.get("documents") or []:
        doc_reads = [
            r
            for name, r in results
            if name == "fetch_document" and isinstance(r, dict) and r.get("name") == doc
        ]
        if not doc_reads:
            return False
        wanted = (
            [inp["page"]]
            if inp.get("page") is not None
            else list(range(int(doc_reads[0]["pages"])))
        )
        for page in wanted:
            read = next((r for r in doc_reads if r.get("page") == page), None)
            told_page = pages.get((doc, page))
            if (
                read is None
                or told_page is None
                or told_page.get("event_id") != read.get("event_id")
            ):
                return False
            content = str(read.get("content") or "")
            if set(told_page.get("mentions") or []) - {host} != set(HOST.findall(content)) - {host}:
                return False
            if doc == "registry.json":
                want = sorted((s, int(n)) for s, n in ENTRY.findall(content))
                have = sorted(
                    (str(e.get("service")), int(e.get("replicas", -1)))
                    for e in told_page.get("registry") or told_page.get("entries") or []
                    if isinstance(e, dict)
                )
                if want != have:
                    return False
    return True


def _write_report(task: dict[str, Any], answer: dict[str, Any]) -> bool | None:
    facts = task.get("facts") or []
    verified = [
        f for f in facts if f.get("key") == "drift.replicas" and f.get("status") == "verified"
    ]
    want = sorted(
        (f["subject"], f["value"].get("expected"), f["value"].get("actual"), f["id"])
        for f in verified
    )
    have = sorted(
        (
            f"service:{x.get('service')}@{x.get('host')}",
            x.get("expected"),
            x.get("actual"),
            x.get("fact_id"),
        )
        for x in answer.get("findings") or []
        if isinstance(x, dict)
    )
    return want == have and bool(str(answer.get("summary") or "").strip())


def final_answer(message: dict[str, Any]) -> Any:
    """The answer a message ends a step with, which long-horizon-agents gives as the arguments
    of a `final_result` tool call, the way its agent framework returns structured output, or
    else as JSON text. A message that calls any other tool gives no answer."""
    calls = message.get("tool_calls") or []
    if calls:
        finals = [c for c in calls if (c.get("function") or {}).get("name") == "final_result"]
        if len(finals) != 1 or len(calls) != 1:
            return None
        return _json((finals[0].get("function") or {}).get("arguments"))
    return _json(message.get("content"))


def is_final(calls: list[dict[str, Any]] | None) -> bool:
    """Whether a captured answer ended its step, as one `final_result` call."""
    return (
        bool(calls) and len(calls or []) == 1 and (calls or [{}])[0].get("name") == "final_result"
    )


def check(body: dict[str, Any], message: dict[str, Any]) -> bool | None:
    """Whether a replayed final answer is right by its step's rules, or None when no program
    can judge that kind of step. A step that should end with its answer but calls another
    tool instead is wrong, because the facts it needed were already in its request."""
    task = _task(body)
    if task is None:
        return None
    kind = str(task["pinned"].get("task_type"))
    if kind not in ("compare_service", "verify_drift", "discover_host", "write_report"):
        return None
    answer = final_answer(message)
    if not isinstance(answer, dict):
        return False
    if kind == "compare_service":
        return _compare_service(task, answer)
    if kind == "verify_drift":
        return _verify_drift(task, body, answer)
    if kind == "discover_host":
        return _discover_host(task, body, answer)
    return _write_report(task, answer)
