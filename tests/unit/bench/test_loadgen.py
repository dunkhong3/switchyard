"""The load generator's arrivals, measurements and summary (design section 15.1)."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from switchyard.bench.loadgen import (
    WORKLOADS,
    OpenAISender,
    Recorder,
    Sample,
    bodies,
    closed_loop,
    measured,
    open_loop,
    poisson_offsets,
    summarize,
    trace_offsets,
)
from switchyard.core.clients import Clients


def test_poisson_arrivals_are_seeded_and_average_the_rate() -> None:
    offsets = poisson_offsets(50.0, 20_000, seed=3)
    assert offsets[0] == 0.0
    assert offsets == poisson_offsets(50.0, 20_000, seed=3)
    assert offsets != poisson_offsets(50.0, 20_000, seed=4)
    gaps = np.diff(offsets)
    assert gaps.mean() == pytest.approx(1 / 50.0, rel=0.03)
    # An exponential gap has a standard deviation equal to its mean.
    assert gaps.std() == pytest.approx(1 / 50.0, rel=0.05)
    with pytest.raises(ValueError):
        poisson_offsets(0.0, 10)


def test_a_trace_replays_relative_to_its_first_arrival(tmp_path: Path) -> None:
    trace = tmp_path / "trace.jsonl"
    trace.write_text("\n".join(json.dumps({"t": t}) for t in (105.0, 100.0, 101.5)) + "\n")
    assert trace_offsets(trace) == [0.0, 1.5, 5.0]
    assert trace_offsets(trace, speed=2.0) == [0.0, 0.75, 2.5]
    (tmp_path / "empty.jsonl").write_text("\n")
    with pytest.raises(ValueError):
        trace_offsets(tmp_path / "empty.jsonl")


def test_workload_bodies_are_the_same_for_the_same_seed() -> None:
    agent = WORKLOADS["agent"]
    a = bodies(agent, "m", 3, seed=1)
    assert a == bodies(agent, "m", 3, seed=1)
    assert a[0]["messages"][0] == a[2]["messages"][0]
    assert a[0]["messages"][0]["role"] == "system"
    assert len(a[0]["messages"][0]["content"]) >= agent.shared_prefix_tokens * 4
    assert a[0]["messages"][1] != a[1]["messages"][1]
    assert a[0]["max_tokens"] == 300
    chat = bodies(WORKLOADS["chat"], "m", 1)[0]
    assert [m["role"] for m in chat["messages"]] == ["user"]


def sample(
    planned: float, sent: float, first: float | None, end: float, out: int = 11, ok: bool = True
) -> Sample:
    return Sample(
        planned=planned, sent=sent, end=end, ok=ok, first=first, output_tokens=out, input_tokens=5
    )


def test_latency_counts_from_the_planned_time() -> None:
    # The request was planned at 0 but went out late at 0.4 s, which a client
    # timing from its own send would hide.
    s = sample(0.0, 0.4, 0.5, 1.5)
    assert s.ttft_ms == pytest.approx(500.0)
    assert s.e2e_ms == pytest.approx(1500.0)
    assert s.tpot_ms == pytest.approx(100.0)
    assert s.meets("batch")
    assert sample(0.0, 0.0, 0.2, 0.7).meets("interactive")
    assert not sample(0.0, 0.0, 1.2, 1.3).meets("interactive")
    assert not sample(0.0, 0.0, 0.2, 2.0).meets("interactive")
    assert not sample(0.0, 0.0, None, 1.0, ok=False).meets("batch")
    assert sample(0.0, 0.0, None, 0.3, out=1).tpot_ms is None


def test_the_recorder_matches_numpy_within_its_precision() -> None:
    values = np.random.default_rng(1).lognormal(3.0, 0.8, size=50_000)
    recorder = Recorder()
    for v in values:
        recorder.record(float(v))
    stats = recorder.stats()
    assert stats is not None
    for name, q in (("p50", 50), ("p90", 90), ("p99", 99), ("p99_9", 99.9)):
        assert stats[name] == pytest.approx(float(np.percentile(values, q)), rel=0.002)
    assert stats["count"] == 50_000
    assert Recorder().stats() is None


def test_warm_up_drops_the_first_requests_or_seconds_whichever_ends_first() -> None:
    samples = [sample(float(i), float(i), float(i) + 0.1, float(i) + 0.2) for i in range(100)]
    assert len(measured(samples, warmup_requests=50, warmup_s=60.0)) == 50
    assert len(measured(samples, warmup_requests=50, warmup_s=10.0)) == 90
    assert measured([], 5, 1.0) == []


def test_summaries_give_throughput_and_goodput() -> None:
    samples = [sample(float(i), float(i), float(i) + 0.1, float(i) + 0.6) for i in range(10)]
    samples.append(sample(10.0, 10.0, 11.5, 12.0))
    samples.append(sample(11.0, 11.0, None, 11.1, ok=False))
    summary = summarize(samples, "interactive", "test")
    assert summary["requests"] == 12
    assert summary["errors"] == 1
    assert summary["window_s"] == pytest.approx(12.0)
    assert summary["throughput"]["requests_per_s"] == pytest.approx(11 / 12.0)
    assert summary["throughput"]["output_tokens_per_s"] == pytest.approx(11 * 11 / 12.0)
    assert summary["goodput"]["share"] == pytest.approx(10 / 12)
    assert summary["latency"]["ttft_ms"]["p50"] == pytest.approx(100.0, rel=0.01)
    empty = summarize([], "batch", "none")
    assert empty["throughput"]["requests_per_s"] == 0.0


async def test_open_loop_sends_on_schedule_while_earlier_requests_still_run() -> None:
    sent: list[float] = []

    async def slow(body: dict[str, Any], planned: float) -> Sample:
        sent.append(time.perf_counter() - planned)
        await asyncio.sleep(0.3)
        return Sample(planned, planned, time.perf_counter(), True)

    start = time.perf_counter()
    samples = await open_loop(slow, [{}] * 5, [0.0, 0.05, 0.1, 0.15, 0.2])
    # Every request went out within a few milliseconds of its plan, although
    # each took 300 ms, which a closed loop of one would have serialized.
    assert max(sent) < 0.03
    assert time.perf_counter() - start < 0.6
    assert len(samples) == 5


async def test_a_closed_loop_keeps_exactly_its_concurrency() -> None:
    inflight = 0
    peak = 0

    async def send(body: dict[str, Any], planned: float) -> Sample:
        nonlocal inflight, peak
        inflight += 1
        peak = max(peak, inflight)
        await asyncio.sleep(0.01)
        inflight -= 1
        return Sample(planned, planned, time.perf_counter(), True)

    samples = await closed_loop(send, lambda i: {"i": i}, concurrency=4, total=40)
    assert len(samples) == 40
    assert peak == 4
    timed = await closed_loop(send, lambda i: {}, concurrency=2, duration_s=0.1)
    assert 10 <= len(timed) <= 30
    with pytest.raises(ValueError):
        await closed_loop(send, lambda i: {}, concurrency=1)


class CountingClients(Clients):
    """Clients that count how often each one is handed out."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.used: dict[int, int] = {}

    def next(self) -> httpx.AsyncClient:
        client = super().next()
        self.used[id(client)] = self.used.get(id(client), 0) + 1
        return client


async def test_the_sender_spreads_its_requests_over_its_clients() -> None:
    # One client's pool walks every connection it holds on each request, which at 64
    # requests in flight made E1's load generator its own bottleneck.
    def reply(request: httpx.Request) -> httpx.Response:
        usage = {"prompt_tokens": 3, "completion_tokens": 2}
        return httpx.Response(200, json={"choices": [], "usage": usage})

    transport = httpx.MockTransport(reply)
    async with CountingClients("http://upstream.test", count=4, transport=transport) as clients:
        sender = OpenAISender(clients, "http://upstream.test/v1", stream=False)
        samples = [await sender({"model": "fake/small", "messages": []}, 0.0) for _ in range(8)]
    assert all(s.ok and s.output_tokens == 2 for s in samples)
    assert sorted(clients.used.values()) == [2, 2, 2, 2]
