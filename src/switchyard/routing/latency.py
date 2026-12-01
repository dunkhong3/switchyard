"""How long a candidate is expected to take, and how far past the latency target (design section 10.5).

Until the measured curves of M11 and the ledger's own history exist, every
model starts from its catalog `latency_prior`, which gives a typical time to
first token and a typical output speed, and a local backend adds a little
for each request already waiting in its queue. Latency is modelled as
log-normal, which is a skewed distribution whose logarithm is normal, so the
90th percentile and the expected overshoot of the target have closed forms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from switchyard.core.snapshot import BackendState
from switchyard.cost.catalog import CatalogEntry

DEFAULT_TTFT_MS = 800.0
DEFAULT_OUTPUT_TPS = 60.0
PREFILL_TPS = 20_000.0
QUEUE_STEP_MS = 30.0
SIGMA = 0.5
Z90 = 1.2815515655446004


@dataclass(frozen=True)
class LatencyEstimate:
    ttft_p50_ms: float
    total_p50_ms: float
    p50_ms: float
    p90_ms: float
    overshoot: float


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def expected_overshoot(median_ms: float, slo_ms: float, sigma: float = SIGMA) -> float:
    """E[max(0, L - SLO)] / SLO for a log-normal L with this median, which is the v of the utility."""
    if slo_ms <= 0:
        return 0.0
    if median_ms <= 0:
        return 0.0
    mu = math.log(median_ms)
    d1 = (mu + sigma * sigma - math.log(slo_ms)) / sigma
    d2 = d1 - sigma
    excess = math.exp(mu + sigma * sigma / 2.0) * _phi(d1) - slo_ms * _phi(d2)
    return max(0.0, excess) / slo_ms


def predict(
    entry: CatalogEntry,
    *,
    input_tokens: int,
    output_tokens: int,
    streaming: bool,
    slo_ms: float,
    backend: BackendState | None = None,
    sigma: float = SIGMA,
) -> LatencyEstimate:
    prior = entry.latency_prior
    ttft = prior.ttft_ms_p50 if prior.ttft_ms_p50 is not None else DEFAULT_TTFT_MS
    tps = prior.output_tps_p50 if prior.output_tps_p50 else DEFAULT_OUTPUT_TPS
    ttft += input_tokens / PREFILL_TPS * 1000.0
    if backend is not None:
        ttft += backend.waiting * QUEUE_STEP_MS
        if backend.asleep:
            ttft += backend.wake_s * 1000.0
    total = ttft + output_tokens / tps * 1000.0
    p50 = ttft if streaming else total
    return LatencyEstimate(
        ttft_p50_ms=ttft,
        total_p50_ms=total,
        p50_ms=p50,
        p90_ms=p50 * math.exp(Z90 * sigma),
        overshoot=expected_overshoot(p50, slo_ms, sigma),
    )
