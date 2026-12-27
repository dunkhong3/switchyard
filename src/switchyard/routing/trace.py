"""Decision traces, their hashes and the text that `switchyard explain` prints (design section 7.10).

A trace is plain JSON, so it can be stored, compared and replayed. Its hash
covers everything except the time the decision took, so replaying the same
request against the same snapshot must give the same hash, which is how
determinism is tested.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from switchyard.routing.escalation import UNFINISHED

# Timings differ on every run, so a trace's hash leaves them out.
UNTIMED = ("decided_in_us", "decided_cpu_us")


def canonical(trace: Mapping[str, Any]) -> str:
    body = {k: v for k, v in trace.items() if k not in UNTIMED}
    return json.dumps(body, sort_keys=True, separators=(",", ":"))


def trace_hash(trace: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical(trace).encode()).hexdigest()


def r6(value: float) -> float:
    """Six decimals, which keeps traces readable and their JSON stable."""
    return round(value, 6)


def _usd(value: Any) -> str:
    return "-" if value is None else f"{float(value):.6f}"


def _num(value: Any, digits: int = 3) -> str:
    return "-" if value is None else f"{float(value):.{digits}f}"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(header)]
    line = "  ".join(h.ljust(w) for h, w in zip(header, widths, strict=True))
    out = [line.rstrip()]
    for row in rows:
        out.append("  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip())
    return out


# Reasons for a move that read as no sentence, since the others are counts such as 'retries 2/2'.
SAID = {UNFINISHED: "the finish check found its work unfinished"}


# What the table of candidates says beside a model.
NOTES = (("chosen", "chosen"), ("meets_floor", "meets the floor"))


def _escalation_line(found: Mapping[str, Any]) -> str:
    """One sentence on how a session in trouble moved to the strong model (design section 7.11)."""
    given: Sequence[str] = found.get("reasons") or ()
    why = ", ".join(SAID.get(reason, reason) for reason in given)
    counts: Mapping[str, Any] = found.get("signals") or {}
    signals = ", ".join(f"{k} {v}" for k, v in counts.items())
    target = found.get("target") or "the strong model"
    if not found.get("applied"):
        return (
            f"The session would have moved to {target}, because {why}, but it was "
            f"{found.get('blocked')}, so it was routed as usual."
        )
    if found.get("held"):
        return f"The session holds {target}, which it moved to on an earlier step because {why}."
    return f"The session moved to {target}, because {why}, with trouble so far of {signals}."


def _ruled_out_line(floor: Mapping[str, Any]) -> str:
    """What follows when the app's reference model misses the floor by its own labels."""
    said = f"The app's reference model {floor.get('reference_model')} misses it by its own labels, "
    if floor.get("lowered_to") is None:
        return said + "so a dearer model needs labels of its own to serve."
    return (
        said + "and no other model meets it or is likely to, so the cheapest one with a predicted "
        f"quality of at least {_num(floor.get('lowered_to'))} serves."
    )


def render_explain(
    request: Mapping[str, Any],
    trace: Mapping[str, Any],
    attempts: Sequence[Mapping[str, Any]],
) -> str:
    """The choice and why, the candidates, what happened, and what the reference or frontier model would have cost."""
    plan = trace.get("plan", {})
    policy = trace.get("policy", {})
    router = trace.get("router", {})
    features = trace.get("features", {})
    lines = [
        f"Request {request['id']} from app {request['app']} asked for {request['requested_model']}.",
        f"Policy {policy.get('name')}@{policy.get('version')} ({policy.get('type')}) with predictor "
        f"{router.get('predictor')}@{router.get('version')} chose {plan.get('model')}, because "
        f"{', '.join(trace.get('reasons', [])) or 'it was pinned'}.",
        f"Task {features.get('task')} ({features.get('task_source')}, confidence "
        f"{_num(features.get('task_conf'), 2)}), prompt family {features.get('prompt_family')}, "
        f"{features.get('turn_kind')}.",
    ]
    floor = trace.get("floor")
    if floor:
        value = _num(floor.get("value"))
        if floor.get("source") == "reference":
            lines.append(
                f"Quality floor {value}, which is the predicted quality of the reference model "
                f"{floor.get('reference_model')} minus the allowed margin."
            )
        else:
            lines.append(f"Quality floor {value}, from the {floor.get('source')} settings.")
            if floor.get("ruled_out"):
                lines.append(_ruled_out_line(floor))
    escalation = trace.get("escalation")
    if escalation:
        lines.append(_escalation_line(escalation))
    lines.append("")
    rows: list[list[str]] = []
    for c in trace.get("candidates", []):
        if "eliminated" in c:
            rows.append(
                [
                    c["model"],
                    "-",
                    "-",
                    _usd(c.get("cost_usd")),
                    "-",
                    "-",
                    f"removed: {c['eliminated']}",
                ]
            )
        else:
            rows.append(
                [
                    c["model"],
                    _num(c.get("q")),
                    _num(c.get("q_lcb")),
                    _usd(c.get("cost_usd")),
                    _num(c.get("latency_p90_ms"), 0),
                    _num(c.get("utility"), 4),
                    ", ".join(said for key, said in NOTES if c.get(key)),
                ]
            )
    if rows:
        lines += _table(["model", "q", "q_lcb", "cost_usd", "p90_ms", "utility", "note"], rows)
        lines.append("")
    lines.append("What happened")
    if attempts:
        attempt_rows = [
            [
                str(a.get("n")),
                str(a.get("backend_id")),
                str(a.get("model")),
                str(a.get("status")),
                _num(a.get("total_ms"), 0),
                _usd(None if a.get("cost_nusd") is None else int(a["cost_nusd"]) / 1e9),
            ]
            for a in attempts
        ]
        lines += _table(["n", "backend", "model", "status", "total_ms", "cost_usd"], attempt_rows)
    else:
        lines.append("No model was called.")
    cost = request.get("cost_nusd")
    lines.append(
        f"Status {request.get('status')} in {_num(request.get('total_ms'), 0)} ms, "
        f"cost ${_usd(None if cost is None else int(cost) / 1e9)}."
    )
    counterfactuals = trace.get("counterfactual", {})
    if counterfactuals:
        lines.append("")
        for label, item in sorted(counterfactuals.items()):
            lines.append(
                f"Always using the {label} model {item['model']} would have cost about ${_usd(item['cost_usd'])}."
            )
    return "\n".join(lines) + "\n"
