"""Replaying an app's captured agent sessions through the gateway, for E6 and E7 (design section 15.3).

An app with `capture: true` keeps the full content of every request it sends,
so a session it ran, which is every request that carried the same session ID,
can be sent again in its original order under another model, policy or
caching setting. Each request goes out exactly as it was captured, with the
answers the app's own model gave earlier in the session, so a replay measures
what each setting costs and how often its answer matches the one the app
accepted, without running any of the app's tools, which is why the design
calls it an offline replay.

A step is scored for agreement only where the app's verifier accepted the
captured answer, which long-horizon-agents reports as a label from the source
'verifier', and only where that answer was a set of tool calls, which code
can compare, and it agrees when it makes the same calls with the same
arguments in any order, compared the way AgentLoop compares a call with its
oracle. Agreement favours the model that wrote most of the accepted answers,
so a step whose captured answer ended it is also scored by its outcome, which
is whether the replayed answer is right by its step's own rules, judged from
the facts and tool results in its request by `lha_verify.check`, and E6 and
E7 report that outcome first and agreement second (M23). A replay reads the
ledger read-only and keeps each request's sensitivity, so a private one never
leaves the machine, and its summary holds only counts, rates and costs, while
the steps themselves stay in the run folder, because captured traffic is never
published (design section 16.3).
"""

from __future__ import annotations

import json
import random
import sqlite3
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

import httpx

from switchyard.agentloop.runner import AgentLoop, mean_interval, normal, refusal
from switchyard.bench.lha_verify import check, is_final
from switchyard.core.clock import utc_iso
from switchyard.core.config import SwitchyardConfig
from switchyard.core.errors import SpendRefused
from switchyard.core.types import CanonicalRequest, CanonicalResponse
from switchyard.evals.stats import wilson
from switchyard.execution.records import decompress
from switchyard.providers.translate.openai_chat import render_request
from switchyard.telemetry.ledger.db import sqlite_path

# What the gateway answers when it reached no model, after its own retries and the loop's, and
# what keeps a model out of reach for a while when the router or the plan finds none to call.
UNREACHED = (429, 502, 503, 504, 529)
FOR_NOW = frozenset({"unhealthy", "rate_limited", "asleep_too_slow", "backend_full"})
QUERY = (
    "SELECT r.id, r.session_id, r.sensitivity, p.request_zst, p.response_zst, f.label "
    "FROM requests r JOIN payloads p ON p.request_id = r.id "
    "LEFT JOIN feedback f ON f.request_id = r.id AND f.source = 'verifier' "
    "WHERE r.app = ? AND r.received_at >= ? AND r.status = 'ok' "
    "AND r.session_id IS NOT NULL AND p.redacted = 0 AND p.response_zst IS NOT NULL "
    "ORDER BY r.received_at, r.id"
)


@dataclass(frozen=True)
class Step:
    """One captured request ready to send again, with the verdict on the answer it got."""

    request_id: str
    body: dict[str, Any]
    task: str | None
    tags: dict[str, str]
    sensitivity: str
    verdict: str | None
    calls: list[dict[str, Any]] | None
    reference: str

    @property
    def scored(self) -> bool:
        return self.verdict == "accept" and self.calls is not None

    @property
    def final(self) -> bool:
        """Whether the captured answer ended the step, which is what an outcome is judged on."""
        return is_final(self.calls)

    @property
    def most(self) -> int | None:
        value = self.body.get("max_completion_tokens") or self.body.get("max_tokens")
        return int(value) if value else None


@dataclass(frozen=True)
class Session:
    id: str
    kind: str
    steps: list[Step]


@dataclass(frozen=True)
class Captured:
    """The sessions of one app chosen for a replay."""

    app: str
    sessions: list[Session]

    @property
    def steps(self) -> int:
        return sum(len(s.steps) for s in self.sessions)

    @property
    def scored(self) -> int:
        return sum(st.scored for s in self.sessions for st in s.steps)

    def note(self) -> str:
        return (
            f"{len(self.sessions)} sessions that the app '{self.app}' ran, with {self.steps} "
            f"requests, were replayed as they were captured, and the {self.scored} requests "
            "whose answers its verifier had accepted were scored by whether the replayed "
            "answer made the same tool calls, while every request that ended its step was "
            "also scored by whether the replayed answer was right by the step's own rules."
        )


def _calls(response: CanonicalResponse) -> list[dict[str, Any]] | None:
    try:
        calls = [
            {"name": c.name, "arguments": json.loads(c.arguments or "{}")}
            for c in response.message.tool_calls
        ]
    except json.JSONDecodeError:
        return None
    return calls or None


def _step(row: sqlite3.Row) -> Step:
    req = CanonicalRequest.model_validate(decompress(row["request_zst"]))
    resp = CanonicalResponse.model_validate(decompress(row["response_zst"]))
    body, _ = render_request(req, model=req.requested_model, stream=False)
    body.pop("model")
    calls = _calls(resp)
    return Step(
        request_id=str(row["id"]),
        body=body,
        task=req.controls.task,
        tags=dict(req.controls.tags),
        sensitivity=str(row["sensitivity"]),
        verdict=row["label"],
        calls=calls,
        reference=json.dumps(calls, sort_keys=True) if calls else resp.message.text(),
    )


def captured_sessions(
    config: SwitchyardConfig,
    app: str,
    since: datetime,
    *,
    limit: int | None = None,
    seed: int = 0,
) -> list[Session]:
    """The sessions an app ran since a moment that its verifier judged, oldest first.

    With a limit it keeps that many, drawn at random with the seed, so a replay
    stays within a budget and can still be repeated exactly.
    """
    path = sqlite_path(config.storage.db_url)
    if path is None or not path.exists():
        raise FileNotFoundError(f"no SQLite ledger at {config.storage.db_url}")
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = list(conn.execute(QUERY, (app, utc_iso(since))))
    finally:
        conn.close()
    grouped: dict[str, list[Step]] = {}
    for row in rows:
        grouped.setdefault(str(row["session_id"]), []).append(_step(row))
    sessions = [
        Session(
            sid, ",".join(f"{k}={v}" for k, v in sorted(steps[0].tags.items())) or "untagged", steps
        )
        for sid, steps in grouped.items()
        if any(step.verdict is not None for step in steps)
    ]
    if limit is not None and limit < len(sessions):
        chosen = set(random.Random(seed).sample(range(len(sessions)), limit))
        sessions = [s for i, s in enumerate(sessions) if i in chosen]
    return sessions


def _key(name: str, arguments: Any) -> str:
    return json.dumps([name, normal(arguments)], sort_keys=True)


def agrees(message: dict[str, Any], calls: Sequence[dict[str, Any]]) -> bool:
    """Whether an answer makes the same tool calls as the accepted one, in any order."""
    made: list[str] = []
    for call in message.get("tool_calls") or []:
        try:
            arguments = json.loads(call["function"].get("arguments") or "{}")
        except json.JSONDecodeError:
            return False
        made.append(_key(call["function"]["name"], arguments))
    return sorted(made) == sorted(_key(c["name"], c["arguments"]) for c in calls)


def unreached(resp: httpx.Response) -> bool:
    """Whether a call failed because no model could be reached, as when the network is down or
    the computer slept, which says nothing about what a model can do. Any other refusal is
    about the request itself, such as one that no model's window can hold."""
    if resp.status_code != 422:
        return resp.status_code in UNREACHED
    details = dict(resp.json().get("switchyard") or {})
    why = {**(details.get("eliminated") or {}), **(details.get("reasons") or {})}
    return not FOR_NOW.isdisjoint(why.values())


@dataclass
class SessionResult:
    session: str
    kind: str
    steps: int = 0
    scored: int = 0
    agreed: int = 0
    errors: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    escalations: int = 0
    seconds: float = 0.0
    models: list[str] = field(default_factory=lambda: list[str]())
    # Steps judged by their outcome, and how many of their replayed answers were right.
    checked: int = 0
    verified: int = 0


@dataclass
class Replay(AgentLoop):
    """AgentLoop's lease, spend guard and retries, sending captured sessions in place of tasks."""

    async def run_session(self, session: Session, lease: str) -> SessionResult:
        result = SessionResult(session.id, session.kind)
        began = time.perf_counter()
        for index, step in enumerate(session.steps):
            controls: dict[str, Any] = {
                "session_id": f"{self.run_id}:{session.id}",
                "lease_id": lease,
                "sensitivity": step.sensitivity,
            }
            if step.task is not None:
                controls["task"] = step.task
            if self.policy is not None:
                controls["policy"] = self.policy
            body = {
                **step.body,
                "messages": [*self.opening(), *step.body["messages"]],
                "model": self.model,
                "metadata": {
                    "eval_item_id": f"{session.id}:{index}",
                    "eval_task": step.task or "tool_step",
                    "eval_gold": step.reference,
                },
                "switchyard": controls,
            }
            reservation = self._reserve([step.body], step.most)
            resp = await self._post("/v1/chat/completions", body)
            result.steps += 1
            result.scored += step.scored
            if resp.status_code != 200:
                if reservation is not None and self.guard is not None:
                    self.guard.release(reservation)
                if resp.status_code == 402:
                    # A lease or a budget refused the call, which ends the arm (AgentLoop's `each`).
                    raise SpendRefused(f"the gateway refused a call: {refusal(resp)}")
                if unreached(resp):
                    raise SpendRefused(f"no model could be reached: {refusal(resp)}")
                result.errors += 1
                continue
            data = resp.json()
            cost = float(resp.headers.get("x-switchyard-cost-usd", "0") or 0)
            if reservation is not None and self.guard is not None:
                self.guard.settle(reservation, round(cost * 1e9))
            usage = data.get("usage") or {}
            result.input_tokens += int(usage.get("prompt_tokens", 0))
            result.cached_input_tokens += int(
                (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            )
            result.output_tokens += int(usage.get("completion_tokens", 0))
            result.cost_usd += cost
            result.escalations += max(
                0, int(resp.headers.get("x-switchyard-cascade-steps", "1")) - 1
            )
            result.models.append(resp.headers.get("x-switchyard-model", ""))
            message = data["choices"][0]["message"]
            if step.scored and step.calls is not None:
                result.agreed += agrees(message, step.calls)
            if step.final and (outcome := check(step.body, message)) is not None:
                result.checked += 1
                result.verified += outcome
        result.seconds = time.perf_counter() - began
        return result

    async def replay(self, sessions: Sequence[Session]) -> dict[str, Any]:
        if self._paid_entries() and self.guard is not None and (why := self.guard.blocked()):
            raise SpendRefused(why)
        lease = await self.open_lease()
        try:
            results, stopped = await self.each(sessions, self.run_session, lease)
        finally:
            summary = await self.close_lease(lease)
        metrics = summarize(results)
        if stopped is not None:
            metrics["stopped"] = stopped
        return {
            "run_id": self.run_id,
            "model": self.model,
            "policy": self.policy,
            "metrics": metrics,
            "lease": summary,
            "results": [asdict(r) for r in results],
        }


def summarize(results: Sequence[SessionResult]) -> dict[str, Any]:
    """The outcome rate and the agreement rate with their 95% intervals, the cost per
    session, per right answer and per agreement, and the rest."""
    scored = sum(r.scored for r in results)
    agreed = sum(r.agreed for r in results)
    rate = wilson(agreed, scored)
    checked = sum(r.checked for r in results)
    verified = sum(r.verified for r in results)
    outcome = wilson(verified, checked)
    cost = sum(r.cost_usd for r in results)
    inputs = sum(r.input_tokens for r in results)
    by_kind: dict[str, Any] = {}
    for kind in sorted({r.kind for r in results}):
        group = [r for r in results if r.kind == kind]
        n, won = sum(r.scored for r in group), sum(r.agreed for r in group)
        interval = wilson(won, n)
        by_kind[kind] = {
            "sessions": len(group),
            "scored": n,
            "agreed": won,
            "low": interval.low,
            "high": interval.high,
            "checked": sum(r.checked for r in group),
            "verified": sum(r.verified for r in group),
        }
    return {
        "sessions": len(results),
        "steps": sum(r.steps for r in results),
        "scored": scored,
        "agreed": agreed,
        "agreement_rate": {"value": rate.estimate, "low": rate.low, "high": rate.high},
        "checked": checked,
        "verified": verified,
        "outcome_rate": {"value": outcome.estimate, "low": outcome.low, "high": outcome.high},
        "errors": sum(r.errors for r in results),
        "cost_usd": cost,
        "cost_per_session_usd": cost / len(results) if results else 0.0,
        "cost_per_agreement_usd": cost / agreed if agreed else None,
        "cost_per_verified_usd": cost / verified if verified else None,
        "escalations": sum(r.escalations for r in results),
        "cache_hit_rate": sum(r.cached_input_tokens for r in results) / inputs if inputs else 0.0,
        "seconds": mean_interval([r.seconds for r in results]),
        "by_kind": by_kind,
    }
