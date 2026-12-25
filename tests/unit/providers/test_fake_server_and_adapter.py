from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from switchyard.core.clients import SHARDS, Clients
from switchyard.core.clock import Deadline, ManualClock, SystemClock
from switchyard.core.errors import (
    InvalidUpstreamRequest,
    Overloaded,
    RateLimited,
    StreamInterrupted,
    UpstreamServerError,
    UpstreamTimeout,
)
from switchyard.core.types import (
    CanonicalRequest,
    Finish,
    Message,
    StreamStart,
    TextPart,
    UsageEvent,
)
from switchyard.providers.anthropic import AnthropicAdapter
from switchyard.providers.base import ProviderRequest, strip_eval_metadata
from switchyard.providers.errors import ANTHROPIC_PATTERNS, classify, retry_after_seconds
from switchyard.providers.fake.engine import FakeEngine
from switchyard.providers.fake.profile import FakeModelProfile, FakeProfile, load_profile
from switchyard.providers.fake.provider import FakeProvider
from switchyard.providers.fake.server import (
    TRACE_BYTES,
    TRACE_EXPORTS,
    create_fake_app,
    metrics_text,
)
from switchyard.providers.openai_compat import OpenAICompatAdapter
from switchyard.providers.profiles import base_root, get_profile

ROOT = Path(__file__).resolve().parents[3]
PROFILE = load_profile(ROOT / "tests/fixtures/fake_profiles/fast.yaml")


def preq(text: str = "hi", model: str = "fake/small", stream: bool = False) -> ProviderRequest:
    req = CanonicalRequest(
        request_id="r",
        received_at=datetime(2026, 1, 1, tzinfo=UTC),
        app="eval",
        key_id="k",
        inbound="openai_chat",
        requested_model=model,
        messages=[Message(role="user", parts=[TextPart(text=text)])],
        stream=stream,
    )
    return ProviderRequest(
        request=req,
        catalog_model=model,
        upstream_model=model,
        max_output_tokens=64,
        eval_metadata={"eval_item_id": "i", "eval_task": "chat", "eval_gold": "gold answer"},
    )


def adapter_for(engine: FakeEngine, profile: str = "vllm") -> OpenAICompatAdapter:
    transport = httpx.ASGITransport(app=create_fake_app(engine))
    return OpenAICompatAdapter(
        "fake-http",
        base_url="http://fake.test/v1",
        profile=get_profile(profile),
        api_key="k-test",  # pragma: allowlist secret
        pass_eval_metadata=True,
        transport=transport,
    )


def deadline() -> Deadline:
    return Deadline.after(SystemClock(), 30)


async def test_adapter_complete_and_stream_through_the_fake_server() -> None:
    adapter = adapter_for(FakeEngine(PROFILE, clock=ManualClock()))
    resp = await adapter.complete(preq(), deadline())
    assert resp.model == "fake/small"
    assert resp.usage.output_tokens > 0
    events = [e async for e in adapter.stream(preq(stream=True), deadline())]
    assert isinstance(events[0], StreamStart)
    assert any(isinstance(e, Finish) for e in events)
    assert isinstance(events[-1], UsageEvent)
    assert (await adapter.health()).ok
    assert (await adapter.count_tokens(preq())) or 0 > 0
    assert adapter.capabilities("fake/small").context_window is None
    await adapter.aclose()


async def test_eval_metadata_reaches_the_fake_only_when_allowed() -> None:
    engine = FakeEngine(PROFILE, clock=ManualClock())
    adapter = adapter_for(engine)
    resp = await adapter.complete(preq(), deadline())
    assert resp.message.text() in ("gold answer", "I am not sure about this one.")
    plain = OpenAICompatAdapter(
        "p",
        base_url="http://fake.test/v1",
        profile=get_profile("generic"),
        transport=httpx.ASGITransport(app=create_fake_app(engine)),
    )
    body, _ = plain._body(preq(), stream=False)
    assert "metadata" not in body
    assert strip_eval_metadata({"eval_gold": "x", "k": "v"}) == {"k": "v"}


@pytest.mark.parametrize(
    ("failures", "error"),
    [({"rate_limit_rate": 1.0}, RateLimited), ({"error_rate": 1.0}, UpstreamServerError)],
)
async def test_adapter_maps_server_failures(
    failures: dict[str, float], error: type[Exception]
) -> None:
    engine = FakeEngine(
        FakeProfile(models={"fake/small": FakeModelProfile(failures=failures)}, time_scale=0.0)
    )
    adapter = adapter_for(engine)
    with pytest.raises(error) as info:
        await adapter.complete(preq(), deadline())
    if isinstance(info.value, RateLimited):
        assert info.value.retry_after_s == 1.0
    with pytest.raises(error):
        _ = [e async for e in adapter.stream(preq(stream=True), deadline())]


async def test_adapter_detects_a_stream_cut_short_and_sleeping_models() -> None:
    engine = FakeEngine(
        FakeProfile(
            models={"fake/small": FakeModelProfile(failures={"midstream_drop_rate": 1.0})},
            time_scale=0.0,
        )
    )
    adapter = adapter_for(engine)
    with pytest.raises(StreamInterrupted):
        _ = [
            e
            async for e in adapter.stream(preq("a b c d e f g h i j k l", stream=True), deadline())
        ]
    sleepy = FakeEngine(PROFILE)
    await sleepy.sleep_model()
    with pytest.raises(Overloaded):
        await adapter_for(sleepy).complete(preq(), deadline())


async def test_adapter_maps_transport_errors() -> None:
    def raiser(exc: Exception) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            raise exc

        return httpx.MockTransport(handler)

    cases = [
        (httpx.ConnectTimeout("x"), UpstreamTimeout),
        (httpx.ReadTimeout("x"), UpstreamTimeout),
        (httpx.ConnectError("x"), UpstreamServerError),
    ]
    for exc, error in cases:
        adapter = OpenAICompatAdapter(
            "t", base_url="http://x.test/v1", profile=get_profile("openai"), transport=raiser(exc)
        )
        with pytest.raises(error):
            await adapter.complete(preq(), deadline())
        assert not (await adapter.health()).ok
        assert await adapter.count_tokens(preq()) is None
    broken = OpenAICompatAdapter(
        "t",
        base_url="http://x.test/v1",
        profile=get_profile("generic"),
        transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"not json")),
    )
    with pytest.raises(UpstreamServerError):
        await broken.complete(preq(), deadline())
    cut = OpenAICompatAdapter(
        "t",
        base_url="http://x.test/v1",
        profile=get_profile("generic"),
        transport=raiser(httpx.RemoteProtocolError("x")),
    )
    with pytest.raises(StreamInterrupted):
        _ = [e async for e in cut.stream(preq(stream=True), deadline())]
    errored = OpenAICompatAdapter(
        "t",
        base_url="http://x.test/v1",
        profile=get_profile("generic"),
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, content=b'data: {"error": {"message": "boom"}}\n\n')
        ),
    )
    with pytest.raises(StreamInterrupted):
        _ = [e async for e in errored.stream(preq(stream=True), deadline())]


async def test_profiles_shape_the_body() -> None:
    adapter = OpenAICompatAdapter(
        "o", base_url="https://api.example.test/v1", profile=get_profile("gemini_openai")
    )
    request = preq()
    body, _ = adapter._body(request, stream=True)
    assert "logprobs" not in body
    assert body["stream_options"] == {"include_usage": True}
    await adapter.aclose()
    with pytest.raises(KeyError):
        get_profile("nope")
    assert get_profile(None).name == "generic"
    assert base_root("http://h:1/v1/") == "http://h:1"
    assert base_root("http://h:1") == "http://h:1"


@pytest.mark.parametrize(
    ("status", "body", "error"),
    [
        (400, "This model's maximum context length is 8192 tokens", "ContextLengthExceeded"),
        (400, "flagged by our content management policy", "ContentFiltered"),
        (401, "bad key", "AuthFailed"),
        (429, "You exceeded your current quota", "AuthFailed"),
        (429, "slow down", "RateLimited"),
        (503, "busy", "Overloaded"),
        (500, "oops", "UpstreamServerError"),
        (400, "bad field", "InvalidUpstreamRequest"),
        (418, "teapot", "InvalidUpstreamRequest"),
        (599, "odd", "UpstreamServerError"),
    ],
)
def test_error_pattern_table(status: int, body: str, error: str) -> None:
    assert type(classify(status, body, {}, backend_id="b")).__name__ == error


def test_anthropic_patterns_and_retry_after() -> None:
    assert (
        type(
            classify(
                400,
                "prompt is too long: 300000 tokens",
                {},
                backend_id="a",
                patterns=ANTHROPIC_PATTERNS,
            )
        ).__name__
        == "ContextLengthExceeded"
    )
    assert (
        type(classify(529, "overloaded", {}, backend_id="a", patterns=ANTHROPIC_PATTERNS)).__name__
        == "Overloaded"
    )
    assert retry_after_seconds({"retry-after": "3"}) == 3.0
    assert retry_after_seconds({"retry-after": "soon"}) is None
    assert retry_after_seconds({}) is None
    assert isinstance(classify(400, "x", {}, backend_id="b"), InvalidUpstreamRequest)


async def test_fake_server_side_endpoints() -> None:
    engine = FakeEngine(PROFILE, clock=ManualClock())
    transport = httpx.ASGITransport(app=create_fake_app(engine))
    async with httpx.AsyncClient(transport=transport, base_url="http://fake.test") as client:
        assert (await client.get("/health")).status_code == 200
        assert [m["id"] for m in (await client.get("/v1/models")).json()["data"]] == [
            "fake/small",
            "fake/large",
        ]
        tok = (
            await client.post("/tokenize", json={"model": "fake/small", "prompt": "abcdefgh"})
        ).json()
        assert tok["count"] == 2
        msgs = (
            await client.post(
                "/tokenize",
                json={"model": "fake/small", "messages": [{"role": "user", "content": "hi"}]},
            )
        ).json()
        assert msgs["count"] > 0
        assert (
            await client.post(
                "/v1/chat/completions",
                json={"model": "nope", "messages": [{"role": "user", "content": "x"}]},
            )
        ).status_code == 404
        assert (
            await client.post("/v1/chat/completions", json={"model": "fake/small"})
        ).status_code == 400
        await client.post(
            "/v1/chat/completions",
            json={"model": "fake/small", "messages": [{"role": "user", "content": "x"}]},
        )
        text = (await client.get("/metrics")).text
        for name in (
            "vllm:num_requests_running",
            "vllm:kv_cache_usage_perc",
            "vllm:prefix_cache_hits_total",
            "vllm:time_to_first_token_seconds_bucket",
        ):
            assert name in text
        assert (await client.post("/sleep", params={"level": 1})).status_code == 200
        assert (await client.get("/is_sleeping")).json() == {"is_sleeping": True}
        assert (await client.post("/wake_up")).status_code == 200
        assert (await client.get("/is_sleeping")).json() == {"is_sleeping": False}
    assert "vllm:engine_sleep_state" in metrics_text(engine)


async def test_the_fake_server_takes_trace_exports_and_counts_them() -> None:
    engine = FakeEngine(PROFILE, clock=ManualClock())
    transport = httpx.ASGITransport(app=create_fake_app(engine))
    async with httpx.AsyncClient(transport=transport, base_url="http://fake.test") as client:
        assert f"{TRACE_EXPORTS} 0" in (await client.get("/metrics")).text
        for body in (b"\x0a\x02\x0a\x00", b"\x0a\x00"):
            sent = await client.post(
                "/v1/traces", content=body, headers={"content-type": "application/x-protobuf"}
            )
            assert sent.status_code == 200
        text = (await client.get("/metrics")).text
    assert f"{TRACE_EXPORTS} 2\n" in text
    assert f"{TRACE_BYTES} 6\n" in text


async def test_a_local_server_gets_small_pools_and_a_hosted_api_one_http2_client() -> None:
    # httpcore walks every connection in a pool on each request, so the requests to a server
    # over plain HTTP go through several clients in turn, which keeps each pool small.
    local = OpenAICompatAdapter(
        "vllm", base_url="http://127.0.0.1:8000/v1", profile=get_profile("vllm")
    )
    hosted = OpenAICompatAdapter(
        "openai", base_url="https://api.openai.test/v1", profile=get_profile("openai")
    )
    native = AnthropicAdapter("anthropic")
    try:
        assert (len(local.clients.all), local.clients.http2) == (SHARDS, False)
        assert (len(hosted.clients.all), hosted.clients.http2) == (1, True)
        assert (len(native.clients.all), native.clients.http2) == (1, True)
        assert local.clients.next() is not local.clients.next()
    finally:
        for adapter in (local, hosted, native):
            await adapter.aclose()


class CountingClients(Clients):
    """Clients that record which one each request went out through."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.used: list[int] = []

    def next(self) -> httpx.AsyncClient:
        client = super().next()
        self.used.append(self.all.index(client))
        return client


async def test_requests_to_a_local_server_go_out_through_each_client_in_turn() -> None:
    engine = FakeEngine(PROFILE, clock=ManualClock())
    adapter = adapter_for(engine)
    # A test's transport gets one client unless it asks for more, so ask for three.
    await adapter.clients.aclose()
    clients = CountingClients(
        adapter.base_url, count=3, transport=httpx.ASGITransport(app=create_fake_app(engine))
    )
    adapter.clients = clients
    try:
        for _ in range(6):
            await adapter.complete(preq(), deadline())
    finally:
        await adapter.aclose()
    assert clients.used == [0, 1, 2, 0, 1, 2]


async def test_every_adapter_reads_the_list_of_models_of_the_fake_server() -> None:
    profile = FakeProfile(
        models={
            "fake/small": FakeModelProfile(),
            "fake/new": FakeModelProfile(created=date(2026, 12, 21)),
        }
    )
    engine = FakeEngine(profile, clock=ManualClock())
    expected = {"fake/small": None, "fake/new": date(2026, 12, 21)}
    transport = httpx.ASGITransport(app=create_fake_app(engine))
    compat = OpenAICompatAdapter(
        "f",
        base_url="http://fake.test/v1",
        profile=get_profile("generic"),
        transport=transport,
    )
    claude = AnthropicAdapter("f", base_url="http://fake.test", transport=transport)
    for adapter in (compat, claude, FakeProvider("f", engine)):
        assert await adapter.models() == expected
        await adapter.aclose()


def test_martllm_profile_declares_cost_field() -> None:
    profile = get_profile("martllm")
    assert profile.cost_field == "cost_usd"
    assert profile.name == "martllm"


def test_martllm_profile_drops_eval_metadata_like_the_others() -> None:
    adapter = OpenAICompatAdapter(
        "p",
        base_url="https://api.martllm.com/v1",
        profile=get_profile("martllm"),
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})),
    )
    body, _ = adapter._body(preq(), stream=False)
    assert "metadata" not in body
