"""Whether routing changes what reaches the model, by comparing routed requests with pinned twins (M27).

When an app allows only one model, routing has nothing to choose, so a
request for `switchyard/auto` should leave the gateway byte for byte as the
same request pinned to that model would, apart from routing metadata, which
the gateway returns to the client and keeps in its ledger but never sends
upstream. This check runs each case twice, once routed and once pinned, each
on a fresh gateway inside this process whose providers are the real
Anthropic and OpenAI-compatible adapters in front of the fake server, records
every request the adapters send, and compares the two lists request by
request, path, headers and body. It leaves out only each request's own trace
headers, which name that request's trace and so differ between any two
requests, and it makes lease ids from the same seed in both runs, because a
session's prompt-cache key names its lease. Nothing reaches a real model.
"""

from __future__ import annotations

import json
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from switchyard.agentloop.hard import hard_tasks
from switchyard.agentloop.runner import AgentLoop
from switchyard.agentloop.tasks import load_tasks
from switchyard.bench.publish import write_report
from switchyard.bench.runs import Run, environment
from switchyard.core.config import SwitchyardConfig
from switchyard.core.config_load import parse_config
from switchyard.cost.catalog import Catalog, load_catalog
from switchyard.evals.inprocess import in_process
from switchyard.execution.gateway import Wiring
from switchyard.providers.fake.engine import FakeEngine
from switchyard.providers.fake.profile import load_profile
from switchyard.providers.fake.server import create_fake_app

ROUTED = "switchyard/auto"
POLICY = "balanced"
PROFILE = Path("tests/fixtures/fake_profiles/fast.yaml")
CATALOG = Path("catalog/models.yaml")
# Each request's own trace, which differs between any two requests, routed or not.
OWN_TRACE = ("traceparent", "tracestate")
# The model behind each adapter, so every case runs once through each.
ADAPTERS = {"anthropic": "fake/large", "openai_compat": "fake/small"}
# A window small enough that the long cases need fitting, and the output limit an app sends
# when its client sets none fills what the prompt leaves of it.
SMALL_WINDOW = 6_000
LONG_TURNS = 12
# Steps of a scripted session, enough for its prompt to pass the size at which the gateway
# starts adding cache breakpoints for the fake's Anthropic model.
SCRIPTED_STEPS = 8


@dataclass(frozen=True)
class Sent:
    path: str
    headers: tuple[tuple[str, str], ...]
    body: bytes

    def shown(self) -> str:
        return f"{self.path} {dict(self.headers)} {self.body.decode()}"


class Recorder(httpx.ASGITransport):
    """The fake server behind an adapter, which keeps every request the adapter sent it."""

    def __init__(self, app: Any) -> None:
        super().__init__(app=app)
        self.sent: list[Sent] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        headers = tuple(
            sorted((k.lower(), v) for k, v in request.headers.items() if k.lower() not in OWN_TRACE)
        )
        self.sent.append(Sent(request.url.path, headers, request.content))
        return await super().handle_async_request(request)


class SeededLeaseIds:
    """Lease ids from a fixed seed, so two runs give their leases the same ids."""

    def __init__(self, seed: int = 7) -> None:
        self.rng = random.Random(seed)

    def __call__(self) -> str:
        return "lse_" + self.rng.randbytes(10).hex()


def parity_config(
    folder: Path, only: str, *, window: int | None = None, transforms: bool = False
) -> SwitchyardConfig:
    """The real adapters in front of the fake server, with every app allowed only one model."""
    folder.mkdir(parents=True, exist_ok=True)
    sized = {"overrides": {"context_window": window}} if window else {}
    app = {"allowed_models": [only], "allow_context_transform": transforms}
    raw: dict[str, Any] = {
        "version": 1,
        "seed": 1234,
        "auth": {"mode": "none"},
        "storage": {"db_url": f"sqlite+aiosqlite:///{folder / 'parity.db'}"},
        "telemetry": {"logging": {"level": "warning", "file": None}},
        "catalog": str(CATALOG),
        "providers": [
            {
                "id": "fake-local",
                "kind": "openai_compat",
                "profile": "openai",
                "base_url": "http://fake.test/v1",
                "local": False,
                "pass_eval_metadata": True,
            },
            {"id": "fake-api", "kind": "anthropic", "base_url": "http://fake.test"},
        ],
        "models": [
            {"id": "fake/small", "provider": "fake-local", **sized},
            {"id": "fake/large", "provider": "fake-api", **sized},
        ],
        "apps": {
            "default": {**app, "cache": {"exact": False, "semantic": False}},
            "eval": {
                **app,
                "loop_guard": False,
                "limits": {"rpm": None, "tpm": None, "concurrent": None},
                "cache": {"exact": False, "semantic": False},
            },
        },
        "router": {"embedder": {"model": "hash"}, "artifacts_dir": str(folder / "artifacts")},
        "evals": {"judge_audit_rate": 0.0},
    }
    return parse_config(raw, env={})


Client = Callable[[httpx.AsyncClient, str, str | None, SwitchyardConfig, Catalog], Awaitable[None]]


@dataclass(frozen=True)
class Case:
    name: str
    what: str
    client: Client
    window: int | None = None
    transforms: bool = False


def _ok(resp: httpx.Response) -> None:
    if resp.status_code != 200:
        raise RuntimeError(f"the gateway answered {resp.status_code}: {resp.text[:300]}")


def _chat_body(model: str, policy: str | None, **extra: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Answer in one short sentence."},
            {"role": "user", "content": "Name a prime number between ten and twenty."},
        ],
        "temperature": 0,
        "max_tokens": 200,
        **extra,
    }
    if policy is not None:
        body["switchyard"] = {"policy": policy}
    return body


TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_order",
        "description": "Look up an order by its number.",
        "parameters": {
            "type": "object",
            "properties": {"order": {"type": "integer"}},
            "required": ["order"],
        },
    },
}


async def chat(client: httpx.AsyncClient, model: str, policy: str | None, *_: Any) -> None:
    _ok(await client.post("/v1/chat/completions", json=_chat_body(model, policy)))


async def tools(client: httpx.AsyncClient, model: str, policy: str | None, *_: Any) -> None:
    body = _chat_body(model, policy, tools=[TOOL], tool_choice="auto")
    body["messages"] += [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup_order", "arguments": '{"order": 3001}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": '{"status": "shipped"}'},
    ]
    _ok(await client.post("/v1/chat/completions", json=body))


async def streaming(client: httpx.AsyncClient, model: str, policy: str | None, *_: Any) -> None:
    body = _chat_body(model, policy, stream=True, stream_options={"include_usage": True})
    async with client.stream("POST", "/v1/chat/completions", json=body) as resp:
        text = "".join([chunk async for chunk in resp.aiter_text()])
    if resp.status_code != 200 or not text.rstrip().endswith("data: [DONE]"):
        raise RuntimeError(f"the stream ended badly: {resp.status_code} {text[-300:]}")


async def anthropic(client: httpx.AsyncClient, model: str, policy: str | None, *_: Any) -> None:
    headers = {"x-switchyard-policy": policy} if policy else {}
    for stream in (False, True):
        body = {
            "model": model,
            "system": "Answer in one short sentence.",
            "max_tokens": 200,
            "tools": [
                {
                    "name": "lookup_order",
                    "description": "Look up an order by its number.",
                    "input_schema": TOOL["function"]["parameters"],
                }
            ],
            "messages": [{"role": "user", "content": "Where is order 3001?"}],
            "stream": stream,
        }
        _ok(await client.post("/v1/messages", json=body, headers=headers))


async def session(
    client: httpx.AsyncClient,
    model: str,
    policy: str | None,
    config: SwitchyardConfig,
    catalog: Catalog,
) -> None:
    """A multi-step agent session through AgentLoop, as E7 runs it, with the same reference."""
    tasks = [*load_tasks()[:2], *hard_tasks(1, 2001, 3)]
    loop = AgentLoop(client, config, catalog, model, "parity", policy, salt="parity")
    report = await loop.run(tasks)
    if report["metrics"]["tasks"] != len(tasks):
        raise RuntimeError("the agent session did not run every task")


def _lines(order: int) -> str:
    """A tool result long enough that a few of them make a prompt worth caching."""
    lines = [
        {"sku": f"SKU-{order}-{n}", "qty": n + 1, "price": f"{10 + n}.99", "damaged": n % 2 == 0}
        for n in range(8)
    ]
    return json.dumps({"order": order, "status": "delivered", "lines": lines})


async def scripted_session(
    client: httpx.AsyncClient, model: str, policy: str | None, *_: Any
) -> None:
    """A multi-step tool session in the OpenAI format whose steps the client scripts, so it grows
    past the size at which the gateway adds cache breakpoints whatever the model answers."""
    controls: dict[str, Any] = {"session_id": "scripted"}
    if policy is not None:
        controls["policy"] = policy
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are the shop's assistant, and you refund damage."},
        {"role": "user", "content": "Refund every damaged line in orders 3001 to 3008."},
    ]
    for step in range(SCRIPTED_STEPS):
        body = {
            "model": model,
            "messages": messages,
            "tools": [TOOL],
            "temperature": 0,
            "max_tokens": 300,
            "switchyard": controls,
        }
        _ok(await client.post("/v1/chat/completions", json=body))
        call = {
            "id": f"call_{step}",
            "type": "function",
            "function": {"name": "lookup_order", "arguments": json.dumps({"order": 3001 + step})},
        }
        messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
        messages.append(
            {"role": "tool", "tool_call_id": call["id"], "content": _lines(3001 + step)}
        )


async def scripted_messages(
    client: httpx.AsyncClient, model: str, policy: str | None, *_: Any
) -> None:
    """The same scripted session in the Anthropic format, with tool_use and tool_result blocks."""
    headers = {"x-switchyard-session": "scripted"}
    if policy is not None:
        headers["x-switchyard-policy"] = policy
    tool = {
        "name": "lookup_order",
        "description": "Look up an order by its number.",
        "input_schema": TOOL["function"]["parameters"],
    }
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Refund every damaged line in orders 3001 to 3008."}
    ]
    for step in range(SCRIPTED_STEPS):
        body = {
            "model": model,
            "system": "You are the shop's assistant, and you refund damage.",
            "max_tokens": 300,
            "tools": [tool],
            "messages": messages,
        }
        _ok(await client.post("/v1/messages", json=body, headers=headers))
        use = {
            "type": "tool_use",
            "id": f"toolu_{step}",
            "name": "lookup_order",
            "input": {"order": 3001 + step},
        }
        result = {"type": "tool_result", "tool_use_id": use["id"], "content": _lines(3001 + step)}
        messages.append({"role": "assistant", "content": [use]})
        messages.append({"role": "user", "content": [result]})


def _long_messages() -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": "Answer briefly."}]
    for i in range(LONG_TURNS):
        messages.append({"role": "user", "content": f"Question {i}: " + "word " * 150})
        messages.append({"role": "assistant", "content": f"Answer {i}: " + "reply " * 150})
    messages.append({"role": "user", "content": "Sum up what we covered."})
    return messages


async def long_without_a_limit(
    client: httpx.AsyncClient, model: str, policy: str | None, *_: Any
) -> None:
    """A long conversation with no output limit, whose prompt fits the window on its own but
    not with the limit the app sends, so the gateway must fit it or refuse it on both paths."""
    body: dict[str, Any] = {"model": model, "messages": _long_messages(), "temperature": 0}
    if policy is not None:
        body["switchyard"] = {"policy": policy}
    await client.post("/v1/chat/completions", json=body)


CASES = (
    Case("chat", "a chat request", chat),
    Case("tools", "a request with tools, a tool call and its result", tools),
    Case("streaming", "a streamed chat request", streaming),
    Case("anthropic", "Anthropic messages with tools, plain and streamed", anthropic),
    Case("session", "multi-step AgentLoop sessions with a lease", session),
    Case("scripted_session", "a scripted multi-step tool session", scripted_session),
    Case(
        "scripted_messages",
        "a scripted multi-step tool session, Anthropic format",
        scripted_messages,
    ),
    Case(
        "long_fitted",
        "a long request with no output limit, fitted",
        long_without_a_limit,
        window=SMALL_WINDOW,
        transforms=True,
    ),
    Case(
        "long_refused",
        "a long request with no output limit, refused",
        long_without_a_limit,
        window=SMALL_WINDOW,
    ),
)


async def capture(folder: Path, only: str, case: Case, *, routed: bool) -> list[Sent]:
    """Every request the adapters sent while one case ran, routed or pinned, on a fresh gateway."""
    side = folder / ("routed" if routed else "pinned")
    config = parity_config(side, only, window=case.window, transforms=case.transforms)
    catalog = load_catalog(config.catalog)
    recorder = Recorder(create_fake_app(FakeEngine(load_profile(PROFILE))))
    wiring = Wiring(
        transports={"fake-local": recorder, "fake-api": recorder}, lease_ids=SeededLeaseIds()
    )
    async with in_process(config, catalog, {}, wiring=wiring) as client:
        await case.client(
            client, ROUTED if routed else only, POLICY if routed else None, config, catalog
        )
    return recorder.sent


def first_difference(routed: list[Sent], pinned: list[Sent]) -> str | None:
    """Where two lists of sent requests first differ, or None when they are the same."""
    for n, (r, p) in enumerate(zip(routed, pinned, strict=False)):
        if r != p:
            return f"request {n} differs\nrouted {r.shown()}\npinned {p.shown()}"
    if len(routed) != len(pinned):
        return f"the routed run sent {len(routed)} requests and the pinned run {len(pinned)}"
    return None


def _features(sent: list[Sent]) -> dict[str, int]:
    """How many sent requests carried a cache breakpoint, a cache key, a stream or a tool result."""
    bodies = [json.loads(s.body) for s in sent if s.body]
    text = [json.dumps(b) for b in bodies]
    return {
        "cache_breakpoints": sum('"cache_control"' in t for t in text),
        "cache_keys": sum("prompt_cache_key" in b for b in bodies),
        "streams": sum(bool(b.get("stream")) for b in bodies),
        "tool_results": sum('"tool_result"' in t or '"role": "tool"' in t for t in text),
    }


async def compare_case(folder: Path, adapter: str, case: Case) -> dict[str, Any]:
    """One case through one adapter, routed and then pinned, and what the two sent upstream."""
    only = ADAPTERS[adapter]
    where = folder / adapter / case.name
    routed = await capture(where, only, case, routed=True)
    pinned = await capture(where, only, case, routed=False)
    identical = sum(r == p for r, p in zip(routed, pinned, strict=False))
    return {
        "case": case.name,
        "what": case.what,
        "adapter": adapter,
        "model": only,
        "requests": len(routed),
        "identical": identical if len(routed) == len(pinned) else 0,
        "difference": first_difference(routed, pinned),
        **_features(routed),
    }


async def run_parity(root: Path = Path("results"), work: Path | None = None) -> dict[str, Any]:
    run = Run("parity", root=root, settings={"policy": POLICY, "adapters": str(sorted(ADAPTERS))})
    folder = work or run.folder / "gateways"
    rows = [
        await compare_case(folder, adapter, case) for adapter in sorted(ADAPTERS) for case in CASES
    ]
    run.raw(rows)
    differing = [r for r in rows if r["difference"] is not None]
    metrics: dict[str, Any] = {
        "cases": len(rows),
        "requests": sum(r["requests"] for r in rows),
        "identical": sum(r["identical"] for r in rows),
        "differing_cases": len(differing),
        "rows": [{k: v for k, v in r.items() if k != "difference"} for r in rows],
    }
    for key in ("cache_breakpoints", "cache_keys", "streams", "tool_results"):
        metrics[key] = sum(r[key] for r in rows)
    run.notes.append(
        "Each case ran routed and pinned on a fresh gateway whose app allows only one model, "
        "and every request the adapters sent was compared, leaving out its own trace headers."
    )
    run.notes += [f"{r['adapter']} {r['case']}: {r['difference'][:400]}" for r in differing]
    summary = run.finish("measured", metrics, environment_=environment())
    write_report(run.folder, summary)
    return summary
