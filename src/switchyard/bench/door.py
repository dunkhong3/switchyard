"""A door by which a program that is not ours calls models through our gateways (M36, ADR 0051).

Every paid call made while developing goes through the spend guard, which
holds the worst that a call can cost against the budget before the call is
made, and our own clients ask it themselves. A benchmark that someone else
wrote calls its models on its own and knows nothing of the guard, so it is
given the address of a door on this machine in place of a provider's, and the
door asks the guard for it.

A door has lines, one for each kind of call, such as the agent under test and
the customer it talks to. A line knows which gateway its calls go to and what
to say in each of them that the caller cannot know, such as the session it
belongs to and the app's task. The caller chooses the line and the
conversation by the address it calls, which is
`/<line>/<conversation>/v1/chat/completions`, and shows the key that the door
made up when it opened, because a door that spends money must not answer
whoever finds its port. The door keeps count of what each conversation cost
on each line. Once a call finds no money or no model it shuts, and it turns
away every call after that, so that a run ends there rather than marking a
model down for something else's failure.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import time
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from switchyard.agentloop.runner import refusal, unreached
from switchyard.core.errors import SpendRefused
from switchyard.cost.catalog import CatalogEntry
from switchyard.evals.spend import Reservation, SpendGuard, worst_case_nusd

# The most a model may write in one call, its reasoning included, so that the worst a call can
# cost is known. It is far more than a step of an agent needs.
MAX_OUTPUT_TOKENS = 8192
# How often the door asks again while no model can be reached, a little later every time, which is
# a minute and a half in all and outlasts a provider's limit by the minute.
WAITS = 12
LONGEST_WAIT_S = 10.0


@dataclass
class Tally:
    """What the calls of one conversation on one line came to."""

    calls: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0
    # The answers that ended because the model had written all it may.
    cut: int = 0
    models: list[str] = field(default_factory=lambda: list[str]())
    requests: list[str] = field(default_factory=lambda: list[str]())
    refused: list[str] = field(default_factory=lambda: list[str]())
    # The messages and the tools of its first call, which show the role the calls are for.
    opening: dict[str, Any] = field(default_factory=lambda: dict[str, Any]())

    def add(self, resp: httpx.Response, seconds: float) -> float:
        """Count an answered call, and return what it cost in dollars."""
        said: dict[str, Any] = resp.json()
        usage = dict(said.get("usage") or {})
        cost = float(resp.headers.get("x-switchyard-cost-usd", "0") or 0)
        self.calls += 1
        self.input_tokens += int(usage.get("prompt_tokens", 0))
        details = dict(usage.get("prompt_tokens_details") or {})
        self.cached_input_tokens += int(details.get("cached_tokens") or 0)
        self.output_tokens += int(usage.get("completion_tokens", 0))
        self.cost_usd += cost
        self.seconds += seconds
        self.cut += any(c.get("finish_reason") == "length" for c in said.get("choices") or [])
        self.models.append(resp.headers.get("x-switchyard-model", ""))
        self.requests.append(resp.headers.get("x-switchyard-request-id", ""))
        return cost


@dataclass
class Line:
    """One kind of call, with the gateway it goes to, the model it names there, what it says to
    the gateway, and the paid models that could answer it."""

    client: httpx.AsyncClient
    model: str
    run_id: str
    app: str
    controls: Mapping[str, Any] = field(default_factory=lambda: dict[str, Any]())
    params: Mapping[str, Any] = field(default_factory=lambda: dict[str, Any]())
    paid: Sequence[CatalogEntry] = ()


def turned_away(status: int, code: str, message: str) -> Response:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


class _Server(uvicorn.Server):
    """A server that leaves signals alone, so an interrupt ends the run and not the door only."""

    @contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield


class Door:
    def __init__(self, guard: SpendGuard) -> None:
        self.guard = guard
        self.key = secrets.token_urlsafe(32)
        self.lines: dict[str, Line] = {}
        self.tallies: dict[tuple[str, str], Tally] = {}
        self.shut: str | None = None
        self.address = ""

    def base(self, line: str, conversation: str) -> str:
        """The address a client is given in place of a provider's."""
        return f"{self.address}/{line}/{conversation}/v1"

    def tally(self, line: str, conversation: str) -> Tally:
        return self.tallies.setdefault((line, conversation), Tally())

    def _hold(self, line: Line, body: Mapping[str, Any]) -> Reservation | None:
        """Hold the worst this call can cost, or raise `SpendRefused` when it does not fit."""
        if not line.paid:
            return None
        tokens = len(json.dumps(body)) // 3 + 1_000
        worst = max(
            worst_case_nusd(e, input_tokens=tokens, max_output_tokens=MAX_OUTPUT_TOKENS)
            for e in line.paid
        )
        return self.guard.reserve(worst)

    async def _call(self, line: Line, body: Mapping[str, Any]) -> httpx.Response:
        headers = {"x-switchyard-app": line.app}
        for waited in range(WAITS):
            resp = await line.client.post("/v1/chat/completions", json=body, headers=headers)
            if not unreached(resp):
                return resp
            asked_for = float(resp.headers.get("retry-after", "0"))
            await asyncio.sleep(min(LONGEST_WAIT_S, max(asked_for, 2.0**waited)))
        return await line.client.post("/v1/chat/completions", json=body, headers=headers)

    async def answer(self, request: Request) -> Response:
        shown = request.headers.get("authorization", "")
        if not secrets.compare_digest(shown.encode(), f"Bearer {self.key}".encode()):
            return turned_away(401, "unknown_caller", "this door has another key")
        name, conversation = request.path_params["line"], request.path_params["conversation"]
        line = self.lines.get(name)
        if line is None:
            return turned_away(404, "unknown_line", f"this door has no line {name}")
        asked: dict[str, Any] = await request.json()
        body = {
            **{k: v for k, v in asked.items() if k != "max_tokens"},
            **line.params,
            "model": line.model,
            "stream": False,
            "max_completion_tokens": MAX_OUTPUT_TOKENS,
            "switchyard": {**line.controls, "session_id": f"{line.run_id}:{conversation}"},
        }
        tally = self.tally(name, conversation)
        tally.opening = tally.opening or {k: asked[k] for k in ("messages", "tools") if k in asked}
        held: Reservation | None = None
        if self.shut is None:
            try:
                held = self._hold(line, body)
            except SpendRefused as exc:
                self.shut = exc.message
        if self.shut is not None:
            tally.refused.append(self.shut)
            return turned_away(402, "door_shut", self.shut)
        cost, began = 0.0, time.perf_counter()
        try:
            resp = await self._call(line, body)
            if resp.status_code == 200:
                cost = tally.add(resp, time.perf_counter() - began)
        finally:
            if held is not None:
                self.guard.settle(held, round(cost * 1e9))
        if resp.status_code != 200:
            why = refusal(resp)
            tally.refused.append(why)
            if resp.status_code == 402:
                self.shut = f"the gateway refused a call: {why}"
            elif unreached(resp):
                self.shut = f"no model could be reached: {why}"
        return Response(resp.content, status_code=resp.status_code, media_type="application/json")

    @asynccontextmanager
    async def open(self) -> AsyncIterator[Door]:
        """Listen on a free port of this machine, which no other machine can reach."""
        route = Route("/{line}/{conversation}/v1/chat/completions", self.answer, methods=["POST"])
        server = _Server(
            uvicorn.Config(
                Starlette(routes=[route]),
                host="127.0.0.1",
                port=0,
                log_level="warning",
                access_log=False,
                lifespan="off",
            )
        )
        serving = asyncio.create_task(server.serve())
        try:
            while not server.started:
                if serving.done():
                    await serving
                    raise RuntimeError("the door did not open")
                await asyncio.sleep(0.01)
            port = server.servers[0].sockets[0].getsockname()[1]
            self.address = f"http://127.0.0.1:{port}"
            yield self
        finally:
            server.should_exit = True
            await serving
