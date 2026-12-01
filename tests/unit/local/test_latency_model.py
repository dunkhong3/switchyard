"""The local latency predictor against the fake engine's simulated latency (an acceptance check of M10)."""

from __future__ import annotations

from pathlib import Path
from statistics import fmean

import pytest
import yaml

from support.gateway import DEFAULT_PROFILE
from support.requests import request, user
from support.virtual import run_virtual
from switchyard.core.clock import ManualClock
from switchyard.local.latency_model import LocalLatencyModel, Sample, fit
from switchyard.providers.fake.engine import FakeEngine
from switchyard.providers.fake.profile import FakeProfile

MODEL = "fake/small"


def engine() -> tuple[FakeEngine, ManualClock]:
    raw = yaml.safe_load(Path(DEFAULT_PROFILE).read_text())
    raw["time_scale"] = 1.0
    clock = ManualClock(auto_advance=False)
    return FakeEngine(FakeProfile.model_validate(raw), clock=clock, seed=3), clock


async def sweep(load: int, offset: int) -> list[Sample]:
    eng, clock = engine()
    state = eng.state[MODEL]

    async def one(i: int) -> Sample:
        words = "lorem ipsum " * (20 + 80 * (i % 5))
        # Each request needs its own ID, because the fake draws its jitter from it.
        req = request(user(f"request {offset}-{i} {words}")).model_copy(
            update={"request_id": f"r-{offset}-{i}"}
        )
        running, waiting = state.running, state.waiting
        resp = await eng.complete(req, MODEL)
        t = resp.timings
        assert t.queue_ms is not None
        assert t.ttft_ms is not None
        assert t.total_ms is not None
        return Sample(
            resp.usage.input_tokens,
            resp.usage.output_tokens,
            running,
            waiting,
            t.queue_ms,
            t.ttft_ms,
            t.total_ms,
        )

    return await run_virtual(clock, [one(i) for i in range(load)])


async def test_the_predictor_is_within_twenty_percent_across_load_levels() -> None:
    training: list[Sample] = []
    for load in (1, 8, 24, 48, 80):
        training += await sweep(load, offset=load)
    model = fit(training, max_num_seqs=32)
    assert 30 <= model.ttft_base_ms <= 50
    assert model.tpot_ms == pytest.approx(8.0, rel=0.25)
    for load in (4, 16, 40, 64):
        held = await sweep(load, offset=1000 + load)
        predicted = fmean(
            model.total_ms(s.prompt_tokens, s.output_tokens, s.running, s.waiting) for s in held
        )
        actual = fmean(s.queue_ms + s.total_ms for s in held)
        assert predicted == pytest.approx(actual, rel=0.20), (load, predicted, actual)


def test_queueing_starts_when_every_slot_is_busy_and_bias_is_learned() -> None:
    model = LocalLatencyModel(
        ttft_base_ms=40,
        prefill_tps=20_000,
        tpot_ms=8,
        slowdown_per_seq=0.03,
        queue_step_ms=100,
        max_num_seqs=4,
    )
    assert model.queue_ms(running=3, waiting=0) == 0.0
    assert model.queue_ms(running=4, waiting=2) == pytest.approx(300.0)
    assert model.per_token_ms(running=0) == pytest.approx(8.0)
    assert model.per_token_ms(running=10) == pytest.approx(8.0 * (1 + 0.03 * 3))
    estimate = model.estimate(
        prompt_tokens=2_000, output_tokens=100, running=0, waiting=0, streaming=True, slo_ms=50
    )
    assert estimate.p50_ms == pytest.approx(140.0)
    assert estimate.overshoot > 1.0
    for _ in range(200):
        model.observe(predicted_ms=model.total_ms(0, 10, 0, 0), actual_ms=2 * (40 + 80))
    assert model.bias == pytest.approx(2.0, rel=0.05)
    with pytest.raises(ValueError):
        fit([], max_num_seqs=4)
