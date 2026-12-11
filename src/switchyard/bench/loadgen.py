"""The load generator and its measurements (design section 15.1).

Latency is measured under open-loop load, which sends each request at its
planned time whether or not earlier ones have finished, either from Poisson
arrivals at a set rate or from a recorded trace of arrival times. Every
latency counts from the planned time rather than the moment the request
went out, so a stalled client or server cannot hide its own delay, which is
the mistake called coordinated omission. Closed-loop load, which keeps a
fixed number of requests in flight and sends the next one when one ends, is
only for peak throughput, and every result names the load it used.

Latencies go into HdrHistogram, which keeps a histogram with a fixed number
of significant digits across a wide range, at microsecond resolution, and
the summary gives p50, p90, p99 and p99.9 of the time to first token
(TTFT), the time per output token after the first (TPOT), the gap between
streamed tokens (ITL) and end-to-end latency. Goodput is the share and rate
of requests that meet every target, which for interactive work is a TTFT of
at most 1 s and a TPOT of at most 50 ms, and for batch work an end-to-end
time of at most 30 s. The first requests of a run are dropped as warm-up.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import random
import time
from collections.abc import Callable, Coroutine, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
from hdrh.histogram import HdrHistogram

from switchyard.core.clients import Clients

Kind = Literal["interactive", "batch"]
TTFT_TARGET_MS = 1_000.0
TPOT_TARGET_MS = 50.0
BATCH_TARGET_MS = 30_000.0
WARMUP_REQUESTS = 50
WARMUP_S = 60.0


@dataclass(frozen=True)
class Workload:
    """A request shape, with an optional prefix that every request of the run shares."""

    name: str
    input_tokens: int
    output_tokens: int
    shared_prefix_tokens: int = 0
    kind: Kind = "interactive"


# The three workloads of experiment E2 (design section 15.3).
WORKLOADS = {
    "chat": Workload("chat", 512, 256),
    "extraction": Workload("extraction", 2_048, 200, kind="batch"),
    "agent": Workload("agent", 6_300, 300, shared_prefix_tokens=6_000),
}
_WORDS = [
    "river",
    "stone",
    "lamp",
    "orbit",
    "maple",
    "copper",
    "signal",
    "harbor",
    "meadow",
    "ledger",
    "violet",
    "summit",
    "pebble",
    "lantern",
    "quartz",
    "canyon",
    "velvet",
    "ember",
    "tundra",
    "beacon",
    "cobalt",
    "prairie",
    "glacier",
    "willow",
    "falcon",
    "saffron",
    "basalt",
    "cinder",
    "marble",
    "thistle",
]


def text_of(tokens: int, rng: random.Random) -> str:
    """Seeded filler of about this many tokens, at four characters to a token."""
    words: list[str] = []
    chars = 0
    while chars < tokens * 4:
        word = rng.choice(_WORDS)
        words.append(word)
        chars += len(word) + 1
    return " ".join(words)


def bodies(workload: Workload, model: str, n: int, seed: int = 7) -> list[dict[str, Any]]:
    """The same n chat requests for a workload on every run with this seed, so configs compare fairly."""
    prefix = (
        text_of(workload.shared_prefix_tokens, random.Random(seed))
        if workload.shared_prefix_tokens
        else ""
    )
    out: list[dict[str, Any]] = []
    for i in range(n):
        rng = random.Random(seed * 1_000_003 + i)
        unique = text_of(max(1, workload.input_tokens - workload.shared_prefix_tokens), rng)
        messages = [{"role": "user", "content": f"{i}. {unique}"}]
        if prefix:
            messages.insert(0, {"role": "system", "content": prefix})
        out.append(
            {
                "model": model,
                "messages": messages,
                "max_tokens": workload.output_tokens,
                "temperature": 0,
            }
        )
    return out


def poisson_offsets(rate: float, n: int, seed: int = 7) -> list[float]:
    """Send times in seconds for n Poisson arrivals at `rate` per second."""
    if rate <= 0 or n <= 0:
        raise ValueError("a Poisson load needs a positive rate and count")
    gaps = np.random.default_rng(seed).exponential(1.0 / rate, size=n)
    return [float(t) for t in np.cumsum(gaps) - gaps[0]]


def trace_offsets(path: Path, speed: float = 1.0) -> list[float]:
    """Send times from a JSON Lines trace whose rows carry `t` in seconds, replayed at `speed` times."""
    times = [float(json.loads(line)["t"]) for line in path.read_text().splitlines() if line.strip()]
    if not times:
        raise ValueError(f"{path} has no arrivals")
    start = min(times)
    return sorted((t - start) / speed for t in times)


@dataclass
class Sample:
    """One request as the client saw it, with times in seconds on the `perf_counter` clock."""

    planned: float
    sent: float
    end: float
    ok: bool
    first: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    gaps_ms: list[float] = field(default_factory=lambda: list[float]())
    error: str | None = None
    workload: str = ""

    @property
    def e2e_ms(self) -> float:
        return (self.end - self.planned) * 1000.0

    @property
    def ttft_ms(self) -> float | None:
        return None if self.first is None else (self.first - self.planned) * 1000.0

    @property
    def tpot_ms(self) -> float | None:
        if self.first is None or self.output_tokens < 2:
            return None
        return (self.end - self.first) * 1000.0 / (self.output_tokens - 1)

    def meets(self, kind: Kind) -> bool:
        if not self.ok:
            return False
        if kind == "batch":
            return self.e2e_ms <= BATCH_TARGET_MS
        ttft = self.ttft_ms if self.ttft_ms is not None else self.e2e_ms
        tpot = self.tpot_ms
        return ttft <= TTFT_TARGET_MS and (tpot is None or tpot <= TPOT_TARGET_MS)


Send = Callable[[dict[str, Any], float], Coroutine[Any, Any, Sample]]


async def open_loop(
    send: Send, requests: Sequence[dict[str, Any]], offsets: Sequence[float]
) -> list[Sample]:
    """Send each request at its planned offset from now, never waiting for earlier ones."""
    start = time.perf_counter()
    tasks: list[asyncio.Task[Sample]] = []
    for body, offset in zip(requests, offsets, strict=True):
        planned = start + offset
        delay = planned - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        tasks.append(asyncio.create_task(send(body, planned)))
    return list(await asyncio.gather(*tasks))


async def closed_loop(
    send: Send,
    request: Callable[[int], dict[str, Any]],
    *,
    concurrency: int,
    duration_s: float | None = None,
    total: int | None = None,
) -> list[Sample]:
    """Keep `concurrency` requests in flight until the time or the count runs out."""
    if duration_s is None and total is None:
        raise ValueError("a closed loop needs a duration or a count")
    stop = time.perf_counter() + duration_s if duration_s is not None else float("inf")
    counter = itertools.count()
    samples: list[Sample] = []

    async def worker() -> None:
        while time.perf_counter() < stop:
            i = next(counter)
            if total is not None and i >= total:
                return
            now = time.perf_counter()
            samples.append(await send(request(i), now))

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return samples


class Recorder:
    """Latencies in milliseconds, kept in an HdrHistogram at microsecond resolution up to an hour."""

    def __init__(self) -> None:
        self.histogram = HdrHistogram(1, 3_600_000_000, 3)

    def record(self, ms: float) -> None:
        self.histogram.record_value(max(1, round(ms * 1000.0)))

    def stats(self) -> dict[str, float] | None:
        h = self.histogram
        if h.get_total_count() == 0:
            return None
        return {
            "p50": h.get_value_at_percentile(50.0) / 1000.0,
            "p90": h.get_value_at_percentile(90.0) / 1000.0,
            "p99": h.get_value_at_percentile(99.0) / 1000.0,
            "p99_9": h.get_value_at_percentile(99.9) / 1000.0,
            "mean": h.get_mean_value() / 1000.0,
            "max": h.get_max_value() / 1000.0,
            "count": float(h.get_total_count()),
        }


def measured(
    samples: Sequence[Sample], warmup_requests: int = WARMUP_REQUESTS, warmup_s: float = WARMUP_S
) -> list[Sample]:
    """The samples after warm-up, which drops the first requests or the first seconds, whichever ends first."""
    ordered = sorted(samples, key=lambda s: s.planned)
    if not ordered:
        return []
    by_time = ordered[0].planned + warmup_s
    return [s for i, s in enumerate(ordered) if i >= warmup_requests or s.planned >= by_time]


def summarize(samples: Sequence[Sample], kind: Kind, load: str) -> dict[str, Any]:
    """Latency percentiles, throughput and goodput of measured samples."""
    recorders = {name: Recorder() for name in ("e2e_ms", "ttft_ms", "tpot_ms", "itl_ms")}
    ok = [s for s in samples if s.ok]
    for s in ok:
        recorders["e2e_ms"].record(s.e2e_ms)
        if s.ttft_ms is not None:
            recorders["ttft_ms"].record(s.ttft_ms)
        if s.tpot_ms is not None:
            recorders["tpot_ms"].record(s.tpot_ms)
        for gap in s.gaps_ms:
            recorders["itl_ms"].record(gap)
    window = (max(s.end for s in samples) - min(s.planned for s in samples)) if samples else 0.0
    good = sum(1 for s in samples if s.meets(kind))
    output = sum(s.output_tokens for s in ok)
    total = output + sum(s.input_tokens for s in ok)

    def rate(x: float) -> float:
        return x / window if window > 0 else 0.0

    return {
        "load": load,
        "kind": kind,
        "requests": len(samples),
        "errors": len(samples) - len(ok),
        "window_s": window,
        "latency": {name: r.stats() for name, r in recorders.items()},
        "throughput": {
            "requests_per_s": rate(len(ok)),
            "output_tokens_per_s": rate(output),
            "total_tokens_per_s": rate(total),
        },
        "goodput": {
            "share": good / len(samples) if samples else 0.0,
            "requests_per_s": rate(good),
        },
    }


@dataclass
class OpenAISender:
    """Sends chat requests to an OpenAI-compatible endpoint and times them from the client's side.

    Each request goes out through the next of several clients, because one client's
    connection pool walks every connection it holds on each request, which at 64 requests
    in flight made the load generator, and not the server, the slowest part of E1.
    """

    clients: Clients
    base_url: str
    stream: bool = True
    extra: dict[str, Any] = field(default_factory=lambda: dict[str, Any]())
    headers: dict[str, str] = field(default_factory=lambda: dict[str, str]())

    async def __call__(self, body: dict[str, Any], planned: float) -> Sample:
        payload = {**body, **self.extra, "stream": self.stream}
        if self.stream:
            payload["stream_options"] = {"include_usage": True}
        sent = time.perf_counter()
        try:
            if self.stream:
                return await self._stream(payload, planned, sent)
            resp = await self.clients.next().post(
                f"{self.base_url}/chat/completions", json=payload, headers=self.headers
            )
            end = time.perf_counter()
            if resp.status_code != 200:
                return Sample(planned, sent, end, False, error=f"http {resp.status_code}")
            usage = resp.json().get("usage") or {}
            return Sample(
                planned,
                sent,
                end,
                True,
                input_tokens=int(usage.get("prompt_tokens") or 0),
                output_tokens=int(usage.get("completion_tokens") or 0),
            )
        except httpx.HTTPError as exc:
            return Sample(planned, sent, time.perf_counter(), False, error=type(exc).__name__)

    async def _stream(self, payload: dict[str, Any], planned: float, sent: float) -> Sample:
        first: float | None = None
        last: float | None = None
        gaps: list[float] = []
        chunks = 0
        usage: dict[str, Any] = {}
        async with self.clients.next().stream(
            "POST", f"{self.base_url}/chat/completions", json=payload, headers=self.headers
        ) as resp:
            if resp.status_code != 200:
                await resp.aread()
                return Sample(
                    planned, sent, time.perf_counter(), False, error=f"http {resp.status_code}"
                )
            async for line in resp.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                event = json.loads(line[6:])
                usage = event.get("usage") or usage
                choices = event.get("choices") or []
                delta = choices[0].get("delta", {}) if choices else {}
                if (
                    delta.get("content")
                    or delta.get("tool_calls")
                    or delta.get("reasoning_content")
                ):
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    elif last is not None:
                        gaps.append((now - last) * 1000.0)
                    last = now
                    chunks += 1
        end = time.perf_counter()
        return Sample(
            planned,
            sent,
            end,
            True,
            first=first,
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or chunks),
            gaps_ms=gaps,
        )
