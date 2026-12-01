"""The latency predictor for a local backend, fitted from measured requests (design section 10.5).

Time to first token is queue wait plus prefill, where prefill is a fixed
start plus the uncached prompt over the prefill rate, and queue wait grows
with the requests waiting ahead once every slot is busy. Each output token
then takes a decode time that grows with the batch it shares, which is
linear in the number of other running requests. The fit is ordinary least
squares on samples from a load sweep, which M11 runs against real
backends and the tests run against the fake engine, and a running average
of the residuals corrects any drift after that.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from switchyard.core.latency import Z90, LatencyEstimate, expected_overshoot


@dataclass(frozen=True)
class Sample:
    """One measured request, with the backend's load as the router saw it when it sent it."""

    prompt_tokens: int
    output_tokens: int
    running: int
    waiting: int
    queue_ms: float
    ttft_ms: float
    total_ms: float


@dataclass
class LocalLatencyModel:
    ttft_base_ms: float
    prefill_tps: float
    tpot_ms: float
    slowdown_per_seq: float
    queue_step_ms: float
    max_num_seqs: int
    sigma: float = 0.25
    bias: float = 1.0

    def queue_ms(self, running: int, waiting: int) -> float:
        """Expected wait for a slot, zero while one is free."""
        if running < self.max_num_seqs:
            return 0.0
        return self.queue_step_ms * (waiting + 1)

    def ttft_ms(self, prompt_tokens: int, running: int, waiting: int) -> float:
        prefill = self.ttft_base_ms + prompt_tokens / self.prefill_tps * 1000.0
        return self.queue_ms(running, waiting) + prefill

    def per_token_ms(self, running: int) -> float:
        batch = min(running + 1, self.max_num_seqs)
        return self.tpot_ms * (1.0 + self.slowdown_per_seq * max(batch - 1, 0))

    def total_ms(self, prompt_tokens: int, output_tokens: int, running: int, waiting: int) -> float:
        raw = self.ttft_ms(prompt_tokens, running, waiting) + output_tokens * self.per_token_ms(
            running
        )
        return raw * self.bias

    def estimate(
        self,
        *,
        prompt_tokens: int,
        output_tokens: int,
        running: int,
        waiting: int,
        streaming: bool,
        slo_ms: float,
    ) -> LatencyEstimate:
        ttft = self.ttft_ms(prompt_tokens, running, waiting) * self.bias
        total = self.total_ms(prompt_tokens, output_tokens, running, waiting)
        p50 = ttft if streaming else total
        return LatencyEstimate(
            ttft_p50_ms=ttft,
            total_p50_ms=total,
            p50_ms=p50,
            p90_ms=p50 * math.exp(Z90 * self.sigma),
            overshoot=expected_overshoot(p50, slo_ms, self.sigma),
        )

    def observe(self, predicted_ms: float, actual_ms: float, alpha: float = 0.05) -> None:
        """Fold one live residual into the bias correction, a running average of actual over predicted."""
        if predicted_ms > 0 and actual_ms > 0:
            self.bias = (1 - alpha) * self.bias + alpha * (actual_ms / (predicted_ms / self.bias))


def fit(samples: Sequence[Sample], max_num_seqs: int) -> LocalLatencyModel:
    """Least-squares fits of prefill, decode and queueing from a load sweep."""
    if len(samples) < 4:
        raise ValueError("a fit needs at least four samples")
    prompts = np.array([s.prompt_tokens for s in samples], dtype=float)
    ttfts = np.array([s.ttft_ms for s in samples], dtype=float)
    design = np.stack([np.ones_like(prompts), prompts], axis=1)
    (base, per_token), *_ = np.linalg.lstsq(design, ttfts, rcond=None)
    decode = [(s.total_ms - s.ttft_ms) / s.output_tokens for s in samples if s.output_tokens > 0]
    others = [min(s.running, max_num_seqs - 1) for s in samples if s.output_tokens > 0]
    x = np.stack([np.ones(len(others)), np.array(others, dtype=float)], axis=1)
    (t0, slope), *_ = np.linalg.lstsq(x, np.array(decode, dtype=float), rcond=None)
    full = [s for s in samples if s.running >= max_num_seqs]
    step = float(np.mean([s.queue_ms / (s.waiting + 1) for s in full])) if full else 0.0
    model = LocalLatencyModel(
        ttft_base_ms=max(0.0, float(base)),
        prefill_tps=1000.0 / per_token if per_token > 1e-9 else 1e9,
        tpot_ms=max(1e-6, float(t0)),
        slowdown_per_seq=max(0.0, float(slope) / float(t0)) if t0 > 0 else 0.0,
        queue_step_ms=step,
        max_num_seqs=max_num_seqs,
    )
    # The spread is that of log(actual / predicted), which the log-normal assumes.
    logs = [
        math.log(
            max(s.queue_ms + s.total_ms, 1e-6)
            / max(model.total_ms(s.prompt_tokens, s.output_tokens, s.running, s.waiting), 1e-6)
        )
        for s in samples
    ]
    model.sigma = float(np.std(logs)) if len(logs) > 2 else 0.25
    return model


def from_fake_profile(profile: Any) -> LocalLatencyModel:
    """The latency model a fake's profile implies, which tests and simulations route with."""
    latency = profile.latency
    capacity = profile.capacity
    verbosity = profile.verbosity
    service = latency.ttft_ms_base + verbosity.mean_tokens * latency.tpot_ms
    return LocalLatencyModel(
        ttft_base_ms=float(latency.ttft_ms_base),
        prefill_tps=float(latency.prefill_tps),
        tpot_ms=float(latency.tpot_ms),
        slowdown_per_seq=float(capacity.decode_slowdown_per_seq),
        queue_step_ms=service / max(int(capacity.max_num_seqs), 1),
        max_num_seqs=int(capacity.max_num_seqs),
        sigma=float(latency.jitter_sigma),
    )


def save_latency(root: Path, model: str, fitted: LocalLatencyModel) -> Path:
    path = root / "latency" / (model.replace("/", "__") + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(fitted), indent=2, sort_keys=True) + "\n")
    return path


def load_latency(root: Path, model: str) -> LocalLatencyModel | None:
    """A latency model measured for this model by a sweep, when one has been saved."""
    path = root / "latency" / (model.replace("/", "__") + ".json")
    if not path.exists():
        return None
    return LocalLatencyModel(**json.loads(path.read_text()))
