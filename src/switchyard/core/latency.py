"""What a latency prediction is, and the expected overshoot of a target under a log-normal spread (design section 10.5).

Both the catalog-based predictor of the router and the fitted predictor of
a local backend give the same kind of estimate, so it lives here, below both.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SIGMA = 0.5
Z90 = 1.2815515655446004


@dataclass(frozen=True)
class LatencyEstimate:
    ttft_p50_ms: float
    total_p50_ms: float
    p50_ms: float
    p90_ms: float
    overshoot: float

    def delayed(self, extra_ms: float, slo_ms: float, sigma: float = 0.0) -> LatencyEstimate:
        """The same estimate pushed back by a fixed delay, such as a sleeping model's wake time,
        which is added to every percentile because it does not vary from request to request."""
        p50 = self.p50_ms + extra_ms
        spread = sigma if sigma > 0 else SIGMA
        return LatencyEstimate(
            ttft_p50_ms=self.ttft_p50_ms + extra_ms,
            total_p50_ms=self.total_p50_ms + extra_ms,
            p50_ms=p50,
            p90_ms=self.p90_ms + extra_ms,
            overshoot=expected_overshoot(p50, slo_ms, spread),
        )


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
