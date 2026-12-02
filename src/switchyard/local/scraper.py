"""Reading a local backend's queue from its metrics endpoint (design section 10.4).

vLLM's metric names live in one table, so a rename in a later release is a
one-line fix, and llama.cpp's names live in a second one. Each scrape keeps the running and waiting counts, KV-cache use,
preemptions and whether the engine is asleep, and the prefix-cache hit rate
is worked out over the last 60 seconds of counter changes. Three failed
scrapes in a row mark a backend degraded, and routing then relies on the
gateway's own in-flight counters alone.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import httpx
from prometheus_client.parser import text_string_to_metric_families

# Our name for each value, and the metric family vLLM reports it under.
NAMES = {
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
    "kv_usage": "vllm:kv_cache_usage_perc",
    "prefix_queries": "vllm:prefix_cache_queries",
    "prefix_hits": "vllm:prefix_cache_hits",
    "preemptions": "vllm:num_preemptions",
    "sleep_state": "vllm:engine_sleep_state",
    "ttft": "vllm:time_to_first_token_seconds",
    "queue_time": "vllm:request_queue_time_seconds",
    "itl": "vllm:inter_token_latency_seconds",
}
# llama.cpp's own names under `--metrics`, which carry no model label and no
# KV-cache share, and count prompt tokens rather than prefix-cache blocks.
LLAMACPP_NAMES = {
    "running": "llamacpp:requests_processing",
    "waiting": "llamacpp:requests_deferred",
    "prefix_queries": "llamacpp:prompt_tokens",
    "prefix_hits": "llamacpp:prompt_tokens_cached",
}
FAMILY = {v: k for k, v in NAMES.items()} | {v: k for k, v in LLAMACPP_NAMES.items()}
DEGRADED_AFTER = 3
HIT_WINDOW_S = 60.0


@dataclass
class Metrics:
    running: int = 0
    waiting: int = 0
    kv_usage: float = 0.0
    prefix_queries: float = 0.0
    prefix_hits: float = 0.0
    preemptions: float = 0.0
    asleep: bool = False
    histograms: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict[str, tuple[float, float]]()
    )

    def mean_s(self, name: str) -> float | None:
        total, count = self.histograms.get(name, (0.0, 0.0))
        return total / count if count else None


def parse(text: str) -> dict[str, Metrics]:
    """Metrics per served model, from Prometheus text, keyed by the `model_name` label."""
    out: dict[str, Metrics] = {}
    for family in text_string_to_metric_families(text):
        # A counter's samples may come under a family named with its `_total`
        # suffix, depending on how the endpoint declares it.
        key = FAMILY.get(family.name) or FAMILY.get(family.name.removesuffix("_total"))
        if key is None:
            continue
        for sample in family.samples:
            labels: dict[str, Any] = dict(sample.labels)
            metrics = out.setdefault(str(labels.get("model_name", "")), Metrics())
            value = float(sample.value)
            if key == "sleep_state":
                if labels.get("sleep_state") == "awake":
                    metrics.asleep = value == 0
            elif key in ("ttft", "queue_time", "itl"):
                total, count = metrics.histograms.get(key, (0.0, 0.0))
                if sample.name.endswith("_sum"):
                    metrics.histograms[key] = (value, count)
                elif sample.name.endswith("_count"):
                    metrics.histograms[key] = (total, value)
            elif key in ("running", "waiting"):
                setattr(metrics, key, int(value))
            elif not sample.name.endswith("_created"):
                setattr(metrics, key, value)
    return out


@dataclass
class BackendHealth:
    metrics: dict[str, Metrics] = field(default_factory=lambda: dict[str, Metrics]())
    failures: int = 0
    scraped_at: float | None = None
    history: dict[str, deque[tuple[float, float, float]]] = field(
        default_factory=lambda: dict[str, deque[tuple[float, float, float]]]()
    )

    @property
    def degraded(self) -> bool:
        return self.failures >= DEGRADED_AFTER

    def prefix_hit_rate(self, model: str) -> float | None:
        """Hits over queries across the last 60 seconds of scrapes."""
        points = self.history.get(model)
        if not points or len(points) < 2:
            return None
        _, q0, h0 = points[0]
        _, q1, h1 = points[-1]
        return (h1 - h0) / (q1 - q0) if q1 > q0 else None


@dataclass
class Scraper:
    client: httpx.AsyncClient
    backends: dict[str, BackendHealth] = field(default_factory=lambda: dict[str, BackendHealth]())

    async def scrape(self, backend_id: str, url: str, now: float) -> BackendHealth:
        health = self.backends.setdefault(backend_id, BackendHealth())
        try:
            resp = await self.client.get(url, timeout=2.0)
            resp.raise_for_status()
            metrics = parse(resp.text)
        except (httpx.HTTPError, ValueError):
            health.failures += 1
            return health
        health.failures = 0
        health.metrics = metrics
        health.scraped_at = now
        for model, m in metrics.items():
            points = health.history.setdefault(model, deque[tuple[float, float, float]]())
            points.append((now, m.prefix_queries, m.prefix_hits))
            while points and now - points[0][0] > HIT_WINDOW_S:
                points.popleft()
        return health

    def is_degraded(self, backend_id: str) -> bool:
        health = self.backends.get(backend_id)
        return health is not None and health.degraded

    def latest(self, backend_id: str, model: str) -> Metrics | None:
        health = self.backends.get(backend_id)
        if health is None or health.degraded:
            return None
        return health.metrics.get(model) or health.metrics.get("")


def metrics_url(base_url: str | None, metrics: str | None) -> str | None:
    """The metrics endpoint, which is the configured one or `/metrics` beside the OpenAI path."""
    if metrics:
        return metrics
    if not base_url:
        return None
    root = base_url.rstrip("/")
    return (root[: -len("/v1")] if root.endswith("/v1") else root) + "/metrics"
