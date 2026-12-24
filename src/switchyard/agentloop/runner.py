"""The AgentLoop runner, a minimal tool-calling loop against the gateway (design section 14.1.1).

Each task runs as the `eval` app in a session of its own, and a run opens one
lease, which caps its spend and whose closing summary reports the run. A step
sends the conversation and the task's tools in the OpenAI chat format, runs
every tool call the answer makes against the task's world, and stops at an
answer with no tool calls or at the task's step limit, after which the
grader judges the final state. The runner speaks the chat format over httpx,
as the eval runner does, so the command needs no SDK installed, while the
SDKs themselves are what `make smoke` checks.

On fake models every step carries the oracle's next call, or its final
answer once the calls are done, as the gold of the eval metadata, which the
gateway accepts only from the `eval` app and never sends to a real model, so
a fake takes each step correctly with the probability of its `tool_step`
skill and the success rates are known in advance (design section 10.7). A
step that matches the oracle moves the oracle on, and one that does not
leaves it where it is, so the fake gets another chance. Paid models go
through the dev spend guard, which reserves each step's worst case first.
"""

from __future__ import annotations

import asyncio
import copy
import json
import math
import statistics
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

import httpx

from switchyard.agentloop.tasks import Call, Task, grade
from switchyard.agentloop.world import tool_specs
from switchyard.core.config import SwitchyardConfig
from switchyard.core.errors import SpendRefused
from switchyard.cost.catalog import Catalog
from switchyard.evals.runner import model_info
from switchyard.evals.spend import Reservation, SpendGuard, worst_case_nusd
from switchyard.evals.stats import Z95, wilson
from switchyard.routing.virtual import VIRTUAL_MODELS

APP = "eval"
SYSTEM = (
    "You are the back-office assistant of a small shop. Use the tools to do exactly what "
    "the user asks, and nothing else, then answer in one or two sentences."
)
# Room for a worked answer, because a task with no calculator makes the agent write out its sums.
MAX_OUTPUT_TOKENS = 2048
RETRY_STATUSES = (429, 503, 529)
RETRIES = 5
# What the gateway answers when it reached no model, after its own retries and the loop's, and
# what keeps a model out of reach for a while when the router or the plan finds none to call.
UNREACHED = (429, 502, 503, 504, 529)
FOR_NOW = frozenset({"unhealthy", "rate_limited", "asleep_too_slow", "backend_full"})


@dataclass
class TaskResult:
    task: str
    level: int
    passed: bool
    failures: list[str]
    steps: int
    stopped: str
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    escalations: int = 0
    seconds: float = 0.0
    models: list[str] = field(default_factory=lambda: list[str]())
    # The step at which the gateway moved the session to the strong model, and how many steps
    # the strong model then answered while the session held it (design section 7.11).
    escalated_at: int | None = None
    escalated_steps: int = 0
    # Why the gateway refused to go on, when that is what ended the task.
    refused: str | None = None


def refusal(resp: httpx.Response) -> str:
    """The code and message of a refused call, such as a lease that has run out."""
    try:
        error = dict(resp.json().get("error") or {})
    except (ValueError, AttributeError):
        return f"{resp.status_code} {resp.text[:200]}"
    return f"{resp.status_code} {error.get('code')}, {error.get('message')}"


def unreached(resp: httpx.Response) -> bool:
    """Whether a call failed because no model could be reached, as when the network is down or
    the computer slept, which says nothing about what a model can do. Any other refusal is
    about the request itself, such as one that no model's window can hold."""
    if resp.status_code != 422:
        return resp.status_code in UNREACHED
    details = dict(resp.json().get("switchyard") or {})
    why = {**(details.get("eliminated") or {}), **(details.get("reasons") or {})}
    return not FOR_NOW.isdisjoint(why.values())


def normal(value: Any) -> Any:
    """A call's arguments in a form where 12.4 and '12.40' compare equal."""
    if isinstance(value, dict):
        return {k: normal(v) for k, v in sorted(value.items())}
    if isinstance(value, list):
        return [normal(v) for v in value]
    if isinstance(value, bool):
        return value
    try:
        return str(Decimal(str(value)).quantize(Decimal("0.01")))
    except (InvalidOperation, ValueError):
        return str(value).strip().lower()


def same_call(name: str, arguments: dict[str, Any], oracle: Call) -> bool:
    return name == oracle.name and normal(arguments) == normal(oracle.arguments)


@dataclass
class AgentLoop:
    client: httpx.AsyncClient
    config: SwitchyardConfig
    catalog: Catalog
    model: str
    run_id: str
    policy: str | None = None
    guard: SpendGuard | None = None
    lease_usd: float = 5.0
    headers: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    # A reference that opens every prompt of the run, so a run never reads a prompt
    # cache that an earlier run wrote for the same requests.
    salt: str | None = None

    def opening(self) -> list[dict[str, Any]]:
        return [{"role": "system", "content": f"Reference {self.salt}."}] if self.salt else []

    def _paid_entries(self) -> list[Any]:
        """The catalog entries of every paid model this run could reach."""
        names = (
            [self.model]
            if self.model not in VIRTUAL_MODELS
            else sorted({b.id for b in self.config.models if b.enabled})
        )
        infos = [model_info(self.config, self.catalog, n) for n in names]
        return [i.entry for i in infos if i.paid and i.entry is not None]

    def _reserve(self, messages: Sequence[Any], most: int | None = None) -> Reservation | None:
        entries = self._paid_entries()
        if not entries:
            return None
        if self.guard is None:
            raise SpendRefused("a paid model needs the dev spend guard")
        tokens = sum(len(json.dumps(m)) for m in messages) // 3 + 1_000
        worst = max(
            worst_case_nusd(e, input_tokens=tokens, max_output_tokens=most or MAX_OUTPUT_TOKENS)
            for e in entries
        )
        return self.guard.reserve(worst)

    async def _post(self, path: str, body: dict[str, Any]) -> httpx.Response:
        headers = {**self.headers, "x-switchyard-app": APP}
        resp = await self.client.post(path, json=body, headers=headers)
        for _ in range(RETRIES):
            if resp.status_code not in RETRY_STATUSES:
                break
            await asyncio.sleep(min(10.0, float(resp.headers.get("retry-after", "1"))))
            resp = await self.client.post(path, json=body, headers=headers)
        return resp

    async def open_lease(self) -> str:
        body = {
            "app": APP,
            "max_usd": self.lease_usd,
            "ttl_s": 6 * 3600,
            "purpose": f"agentloop {self.run_id}",
        }
        resp = await self._post("/v1/leases", body)
        if resp.status_code != 200:
            raise RuntimeError(f"the lease was refused: {resp.status_code} {resp.text[:300]}")
        return str(resp.json()["id"])

    async def close_lease(self, lease: str) -> dict[str, Any]:
        resp = await self._post(f"/v1/leases/{lease}/close", {})
        return dict(resp.json().get("summary") or {}) if resp.status_code == 200 else {}

    async def run_task(self, task: Task, lease: str) -> TaskResult:
        world = task.world()
        start = copy.deepcopy(world.state)
        messages: list[dict[str, Any]] = [
            *self.opening(),
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": task.instruction},
        ]
        result = TaskResult(task.id, task.level, False, [], 0, "max_steps")
        cursor, answer = 0, ""
        began = time.perf_counter()
        for step in range(task.max_steps):
            gold = (
                json.dumps(task.oracle[cursor].model_dump(), sort_keys=True)
                if cursor < len(task.oracle)
                else task.answer
            )
            controls: dict[str, Any] = {"session_id": f"{self.run_id}:{task.id}", "lease_id": lease}
            if self.policy is not None:
                controls["policy"] = self.policy
            body = {
                "model": self.model,
                "messages": messages,
                "tools": tool_specs(tuple(task.tools)),
                "temperature": 0,
                "max_completion_tokens": MAX_OUTPUT_TOKENS,
                "metadata": {
                    "eval_item_id": f"{task.id}:{step}",
                    "eval_task": "tool_step",
                    "eval_gold": gold,
                },
                "switchyard": controls,
            }
            reservation = self._reserve(messages)
            resp = await self._post("/v1/chat/completions", body)
            if resp.status_code != 200:
                if reservation is not None and self.guard is not None:
                    self.guard.release(reservation)
                why = refusal(resp)
                if resp.status_code == 402:
                    # A lease or a budget refused the call, which ends the arm with the tasks
                    # it finished, as a refusal of the spend guard does, rather than counting
                    # this task as the model's failure.
                    raise SpendRefused(f"the gateway refused a call: {why}")
                if unreached(resp):
                    # So does an outage, which says as little about the model.
                    raise SpendRefused(f"no model could be reached: {why}")
                result.stopped, result.refused = "error", why
                result.failures = [f"the gateway answered {resp.status_code}"]
                break
            data = resp.json()
            cost = float(resp.headers.get("x-switchyard-cost-usd", "0") or 0)
            if reservation is not None and self.guard is not None:
                self.guard.settle(reservation, round(cost * 1e9))
            usage = data.get("usage") or {}
            result.steps = step + 1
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
            if "x-switchyard-escalated" in resp.headers:
                result.escalated_steps += 1
                if result.escalated_at is None:
                    result.escalated_at = step
            message = data["choices"][0]["message"]
            calls = message.get("tool_calls") or []
            if not calls:
                answer, result.stopped = str(message.get("content") or ""), "answer"
                break
            messages.append(
                {"role": "assistant", "content": message.get("content"), "tool_calls": calls}
            )
            for call in calls:
                name = call["function"]["name"]
                try:
                    arguments = json.loads(call["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    arguments = None
                if not isinstance(arguments, dict):
                    content = json.dumps({"error": "the arguments were not a JSON object"})
                else:
                    content = world.call(name, arguments)
                    if cursor < len(task.oracle) and same_call(
                        name, arguments, task.oracle[cursor]
                    ):
                        cursor += 1
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
        result.seconds = time.perf_counter() - began
        if result.stopped != "error":
            graded = grade(task, world, start, answer)
            result.passed, result.failures = graded.passed, graded.failures
            if result.stopped == "max_steps":
                result.passed = False
                result.failures.append(f"stopped at the step limit of {task.max_steps}")
        return result

    async def each(
        self, items: Sequence[Any], run_one: Callable[[Any, str], Awaitable[Any]], lease: str
    ) -> tuple[list[Any], str | None]:
        """Run each item in turn until a call finds no money or no model, which ends the arm
        with the items it finished rather than losing them, and say why it stopped, if it did."""
        done: list[Any] = []
        for item in items:
            try:
                done.append(await run_one(item, lease))
            except SpendRefused as exc:
                return done, exc.message
        return done, None

    async def run(self, tasks: Sequence[Task]) -> dict[str, Any]:
        if self._paid_entries() and self.guard is not None and (why := self.guard.blocked()):
            raise SpendRefused(why)
        lease = await self.open_lease()
        try:
            results, stopped = await self.each(tasks, self.run_task, lease)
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


def mean_interval(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "low": 0.0, "high": 0.0}
    mean = statistics.fmean(values)
    half = Z95 * statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return {"mean": mean, "low": mean - half, "high": mean + half}


def summarize(results: Sequence[TaskResult]) -> dict[str, Any]:
    """Success rate, cost per success and the rest, each with a 95% interval where it has one."""
    passed = sum(r.passed for r in results)
    rate = wilson(passed, len(results))
    cost = sum(r.cost_usd for r in results)
    inputs = sum(r.input_tokens for r in results)
    by_level: dict[str, Any] = {}
    for level in sorted({r.level for r in results}):
        group = [r for r in results if r.level == level]
        won = sum(r.passed for r in group)
        interval = wilson(won, len(group))
        by_level[str(level)] = {
            "tasks": len(group),
            "passed": won,
            "low": interval.low,
            "high": interval.high,
        }
    return {
        "tasks": len(results),
        "passed": passed,
        "success_rate": {"value": rate.estimate, "low": rate.low, "high": rate.high},
        "cost_usd": cost,
        "cost_per_success_usd": cost / passed if passed else None,
        "steps": mean_interval([float(r.steps) for r in results]),
        "tokens": mean_interval([float(r.input_tokens + r.output_tokens) for r in results]),
        "escalations": sum(r.escalations for r in results),
        "sessions_escalated": sum(r.escalated_at is not None for r in results),
        "escalated_steps": sum(r.escalated_steps for r in results),
        "cache_hit_rate": sum(r.cached_input_tokens for r in results) / inputs if inputs else 0.0,
        "seconds": mean_interval([r.seconds for r in results]),
        "by_level": by_level,
    }
