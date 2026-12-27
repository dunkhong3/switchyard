"""How long a candidate is expected to take, and how far past the latency target (design section 10.5).

A hosted model's time to first token and output speed come from its last
answers in the ledger, which the snapshot carries, and until it has enough
of them from its catalog `latency_prior`, which we filled from our saved
runs, or from a guess that is the same for every model. How long the prompt
is adds nothing to a hosted model's time, because our rows show no effect of
it, while on a local backend that has no fitted model yet the prompt and
every request already waiting add a little. Latency is modelled as
log-normal, which is a skewed distribution whose logarithm is normal, so the
90th percentile and the expected overshoot of the target have closed forms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from switchyard.core.latency import SIGMA, Z90, LatencyEstimate, expected_overshoot
from switchyard.core.snapshot import BackendState
from switchyard.cost.catalog import CatalogEntry

DEFAULT_TTFT_MS = 800.0
DEFAULT_OUTPUT_TPS = 60.0
PREFILL_TPS = 20_000.0
QUEUE_STEP_MS = 30.0


@dataclass(frozen=True)
class Speed:
    """A model's typical time to its first token, and the tokens a second it writes after that."""

    ttft_ms: float
    output_tps: float


def catalog_speed(entry: CatalogEntry | None) -> Speed:
    """What the catalog says of a model's speed, with the same guess for every model it says nothing of."""
    prior = entry.latency_prior if entry is not None else None
    ttft = prior.ttft_ms_p50 if prior is not None else None
    tps = prior.output_tps_p50 if prior is not None else None
    return Speed(ttft if ttft is not None else DEFAULT_TTFT_MS, tps or DEFAULT_OUTPUT_TPS)


def predict(
    entry: CatalogEntry,
    *,
    input_tokens: int,
    output_tokens: int,
    streaming: bool,
    slo_ms: float,
    local: bool = False,
    backend: BackendState | None = None,
    sigma: float = SIGMA,
) -> LatencyEstimate:
    speed = catalog_speed(entry)
    if backend is not None and backend.ttft_ms is not None and backend.output_tps:
        speed = Speed(backend.ttft_ms, backend.output_tps)
    ttft = speed.ttft_ms
    if local:
        ttft += input_tokens / PREFILL_TPS * 1000.0
    if backend is not None:
        ttft += backend.waiting * QUEUE_STEP_MS
        if backend.asleep:
            ttft += backend.wake_s * 1000.0
    total = ttft + output_tokens / speed.output_tps * 1000.0
    p50 = ttft if streaming else total
    return LatencyEstimate(
        ttft_p50_ms=ttft,
        total_p50_ms=total,
        p50_ms=p50,
        p90_ms=p50 * math.exp(Z90 * sigma),
        overshoot=expected_overshoot(p50, slo_ms, sigma),
    )


__all__ = [
    "SIGMA",
    "Z90",
    "LatencyEstimate",
    "Speed",
    "catalog_speed",
    "expected_overshoot",
    "predict",
]
