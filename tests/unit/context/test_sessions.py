from __future__ import annotations

from typing import Any

import pytest

from support.requests import request, user
from support.routing import candidate, decision_input, router
from switchyard.context.sessions import (
    HitModel,
    ModelPrefix,
    SessionStore,
    bucket,
    common_prefix,
    rolling_hashes,
)
from switchyard.core.snapshot import Snapshot
from switchyard.core.types import Message, TextPart
from switchyard.routing.predictors.base import LabelStats

SNAP = Snapshot(taken_at="2026-12-01T00:00:00Z", lambda_=40.0, mu=0.0)


def assistant(text: str) -> Message:
    return Message(role="assistant", parts=[TextPart(text=text)])


def test_rolling_hashes_share_a_growing_conversation_s_prefix() -> None:
    first = request(user("hello"), system="sys")
    second = request(user("hello"), assistant("hi"), user("more"), system="sys")
    a, ta = rolling_hashes(first)
    b, tb = rolling_hashes(second)
    assert common_prefix(a, b) == 2
    assert ta[:2] == tb[:2]
    assert tb == sorted(tb)
    other, _ = rolling_hashes(request(user("hello"), system="other"))
    assert common_prefix(a, other) == 0


def test_sessions_expire_and_stay_bounded() -> None:
    store = SessionStore(max_sessions=2, implicit_ttl_s=10, explicit_ttl_s=100)
    s = store.get("a", "app", now=0.0, explicit=False)
    s.turns = 3
    assert store.get("a", "app", now=5.0, explicit=False).turns == 3
    assert store.get("a", "app", now=50.0, explicit=False).turns == 0
    named = store.get("b", "app", now=0.0, explicit=True)
    named.turns = 1
    assert store.get("b", "app", now=50.0, explicit=True).turns == 1
    store.get("c", "app", now=60.0, explicit=False)
    assert len(store) == 2
    session = store.get("d", "app", now=0.0, explicit=False)
    for t in (0.0, 30.0, 60.0):
        session.times.append(t)
    assert session.rate_per_minute(now=60.0) == pytest.approx(2.0)
    hashes, tokens = rolling_hashes(request(user("x")))
    session.models["m"] = ModelPrefix(sent_at=0.0, hashes=hashes, tokens=tokens)
    assert session.prefix_tokens("m", hashes) == (tokens[-1], 0.0)
    assert session.prefix_tokens("other", hashes) == (0, None)


def test_the_hit_model_starts_from_the_lifetime_and_learns() -> None:
    hits = HitModel()
    assert hits.p_hit("anthropic", 60, ttl_s=300) == 1.0
    assert hits.p_hit("anthropic", 400, ttl_s=300) == 0.0
    assert hits.p_hit("vllm", 60, ttl_s=None) == pytest.approx(0.8)
    for _ in range(5):
        hits.observe("vllm", 60, expected_tokens=1000, cached_tokens=500)
    assert hits.p_hit("vllm", 30, ttl_s=None) == pytest.approx(0.5)
    hits.observe("vllm", 60, expected_tokens=0, cached_tokens=10)
    assert bucket(10_000) == 4


def models() -> list[Any]:
    cache = {"mode": "explicit", "read_multiplier": 0.1, "write_multipliers": {"5m": 1.25}}
    return [
        candidate(
            "fake/current",
            input_per_mtok=3.0,
            output_per_mtok=15.0,
            tiers=[],
            cache=cache,
            quality_prior={"default": 0.9},
        ),
        candidate(
            "fake/rival",
            input_per_mtok=2.7,
            output_per_mtok=15.0,
            tiers=[],
            cache=cache,
            quality_prior={"default": 0.9},
        ),
    ]


def labels(cands: list[Any]) -> LabelStats:
    stats = LabelStats()
    for c in cands:
        for _ in range(300):
            stats.add(model=c.model, task="qa", family=None, label=0.9)
    return stats


def test_a_session_stays_put_unless_moving_gains_more_than_the_switch_cost() -> None:
    """An acceptance check of M9 (design section 7.8)."""
    cands = models()
    req = request(user("What is the capital of France? " * 300))
    common: dict[str, Any] = {
        "floor": 0.5,
        "task_hint": "qa",
        "tokens": 20_000,
        "session_model": "fake/current",
    }
    # The rival is a little cheaper, but the current model has the prefix cached.
    warm = decision_input(req, cands, cached_prefix={"fake/current": 19_000}, **common)
    assert router(cands, labels(cands)).decide(warm, SNAP).model == "fake/current"
    # Even with nothing cached, a small saving is inside the switch margin.
    cold = decision_input(req, cands, switch_margin=0.5, **common)
    stay = router(cands, labels(cands)).decide(cold, SNAP)
    assert stay.model == "fake/current"
    assert "session_sticky" in stay.trace["reasons"]
    # A far cheaper rival wins even against a warm cache.
    cheap = [
        cands[0],
        candidate(
            "fake/rival",
            input_per_mtok=0.03,
            output_per_mtok=0.15,
            tiers=[],
            quality_prior={"default": 0.9},
        ),
    ]
    moved = decision_input(req, cheap, cached_prefix={"fake/current": 19_000}, **common)
    assert router(cheap, labels(cheap)).decide(moved, SNAP).model == "fake/rival"


def test_changing_provider_family_can_carry_a_consistency_cost() -> None:
    cands = [
        candidate(
            "fake/a",
            provider_family="alpha",
            input_per_mtok=1.0,
            output_per_mtok=1.0,
            tiers=[],
            quality_prior={"default": 0.9},
        ),
        candidate(
            "fake/b",
            provider_family="beta",
            input_per_mtok=0.9,
            output_per_mtok=0.9,
            tiers=[],
            quality_prior={"default": 0.9},
        ),
    ]
    req = request(user("hi"))
    free = decision_input(req, cands, floor=0.5, task_hint="qa", switch_margin=0.0)
    assert router(cands, labels(cands)).decide(free, SNAP).model == "fake/b"
    loyal = decision_input(
        req,
        cands,
        floor=0.5,
        task_hint="qa",
        switch_margin=0.0,
        session_family="alpha",
        kappa_consistency=0.5,
    )
    assert router(cands, labels(cands)).decide(loyal, SNAP).model == "fake/a"
