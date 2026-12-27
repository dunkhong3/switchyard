from __future__ import annotations

import asyncio
import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pytest

from support.catalog import entry
from support.requests import request, user
from switchyard.core.config import PriorConfig
from switchyard.core.snapshot import BackendState
from switchyard.routing.embed import (
    EmbeddingService,
    FastEmbedEmbedder,
    HashEmbedder,
    make_embedder,
)
from switchyard.routing.features import extract
from switchyard.routing.latency import expected_overshoot, predict
from switchyard.routing.predictors.base import LabelStats, QualityEstimate
from switchyard.routing.predictors.prior import PriorPredictor


def test_hash_embeddings_are_unit_length_deterministic_and_topical() -> None:
    emb = HashEmbedder()
    rows = emb.embed(
        ["the cat sat on the mat", "the cat sat on a mat", "quarterly revenue report", ""]
    )
    assert rows.shape == (4, 384)
    np.testing.assert_allclose(np.linalg.norm(rows[:3], axis=1), 1.0, rtol=1e-5)
    assert float(rows[0] @ rows[1]) > float(rows[0] @ rows[2])
    np.testing.assert_array_equal(emb.embed(["the cat sat on the mat"])[0], rows[0])
    assert not rows[3].any()
    assert make_embedder("hash@64").dim == 64
    assert isinstance(make_embedder("BAAI/bge-small-en-v1.5"), FastEmbedEmbedder)


class Counting:
    name = "counting"
    dim = 4

    def __init__(self, fail: bool = False) -> None:
        self.calls: list[int] = []
        self.fail = fail

    def embed(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        self.calls.append(len(texts))
        if self.fail:
            raise RuntimeError("model missing")
        return np.ones((len(texts), self.dim), dtype=np.float32)


async def test_concurrent_requests_share_one_batch_and_repeats_hit_the_cache() -> None:
    inner = Counting()
    service = EmbeddingService(inner, max_items=16, max_wait_ms=20)
    vectors = await asyncio.gather(*(service.embed(f"text {i}") for i in range(5)))
    assert inner.calls == [5]
    assert all(v.shape == (4,) for v in vectors)
    await service.embed("text 0")
    assert service.hits == 1
    assert inner.calls == [5]
    full = EmbeddingService(inner, max_items=2, max_wait_ms=1_000)
    await asyncio.gather(full.embed("a"), full.embed("b"))
    assert inner.calls[-1] == 2
    service.close()
    full.close()


async def test_an_embedder_failure_reaches_every_waiter() -> None:
    service = EmbeddingService(Counting(fail=True), max_wait_ms=1)
    results = await asyncio.gather(service.embed("a"), service.embed("b"), return_exceptions=True)
    assert all(isinstance(r, RuntimeError) for r in results)
    service.close()


async def test_the_cache_is_bounded() -> None:
    service = EmbeddingService(Counting(), max_items=1, cache_size=2)
    for text in ("a", "b", "c"):
        await service.embed(text)
    assert service.cached("a") is None
    assert service.cached("c") is not None
    service.close()


def test_overshoot_matches_a_monte_carlo_estimate() -> None:
    rng = np.random.default_rng(7)
    for median, slo in ((800.0, 1_000.0), (2_000.0, 1_000.0), (100.0, 5_000.0)):
        samples = rng.lognormal(math.log(median), 0.5, 400_000)
        expected = float(np.maximum(samples - slo, 0).mean() / slo)
        assert expected_overshoot(median, slo) == pytest.approx(expected, rel=0.03, abs=1e-4)
    assert expected_overshoot(100.0, 0.0) == 0.0


def test_latency_follows_the_catalog_prior_and_the_queue() -> None:
    e = entry(latency_prior={"ttft_ms_p50": 200, "output_tps_p50": 50})
    base = predict(e, input_tokens=0, output_tokens=100, streaming=False, slo_ms=10_000)
    assert base.total_p50_ms == pytest.approx(2_200)
    assert base.p90_ms > base.p50_ms
    stream = predict(e, input_tokens=0, output_tokens=100, streaming=True, slo_ms=10_000)
    assert stream.p50_ms == pytest.approx(200)
    busy = predict(
        e,
        input_tokens=0,
        output_tokens=0,
        streaming=True,
        slo_ms=1_000,
        backend=BackendState(waiting=10, asleep=True, wake_s=2),
    )
    assert busy.ttft_p50_ms == pytest.approx(200 + 300 + 2_000)
    assert busy.overshoot > 1.0


def test_what_the_ledger_says_of_a_hosted_model_takes_the_place_of_the_catalogs_prior() -> None:
    e = entry(latency_prior={"ttft_ms_p50": 200, "output_tps_p50": 50})
    ask = {"output_tokens": 100, "streaming": False, "slo_ms": 10_000}
    learned = BackendState(ttft_ms=700.0, output_tps=200.0)
    assert predict(e, input_tokens=0, backend=learned, **ask).p50_ms == pytest.approx(1_200)
    assert predict(e, input_tokens=0, backend=BackendState(), **ask).p50_ms == pytest.approx(2_200)
    # A long prompt slows our own backend and not a provider's, whose rows show no effect of it.
    assert predict(e, input_tokens=10_000, **ask).p50_ms == pytest.approx(2_200)
    assert predict(e, input_tokens=10_000, local=True, **ask).p50_ms == pytest.approx(2_700)


def test_prior_starts_from_the_catalog_with_wide_uncertainty() -> None:
    e = entry(quality_prior={"default": 0.8, "code": 0.9})
    feats = extract(request(user("x")), input_tokens={}, sensitivity="internal")
    prior = PriorPredictor({"fake/priced": e})
    q = prior.predict(feats, ["fake/priced"])["fake/priced"]
    assert q.mean == pytest.approx(0.8)
    assert q.std == pytest.approx(math.sqrt(0.8 * 0.2 / 5))
    assert q.support == 0.0
    assert isinstance(q, QualityEstimate)
    assert prior.estimate("fake/priced", "code", None).mean == pytest.approx(0.9)
    assert prior.estimate("unknown/model", "qa", None).mean == pytest.approx(0.7)


def test_labels_move_the_prior_and_families_count_after_as_many_as_the_rule_says() -> None:
    stats = LabelStats()
    rule = PriorConfig(count="request", family_min=20, family_certainty="task")
    prior = PriorPredictor({"fake/priced": entry(quality_prior={"default": 0.8})}, stats, rule=rule)
    for _ in range(16):
        stats.add(model="fake/priced", task="qa", family="fam", label=0.0)
    q = prior.estimate("fake/priced", "qa", "fam")
    # The centre falls to (4 x 0.8 + 0) / 20 = 0.16, then 16 failures pull qa to 0.032.
    assert q.mean == pytest.approx((0 + 4 * 0.16) / 20)
    assert q.support == 16
    for _ in range(4):
        stats.add(model="fake/priced", task="qa", family="fam", label=0.0)
    assert prior.estimate("fake/priced", "qa", "fam").support == 40
    assert prior.estimate("fake/priced", "qa", "other-family").support == 20
    with pytest.raises(ValueError):
        stats.add(model="m", task="qa", family=None, label=1.5)
