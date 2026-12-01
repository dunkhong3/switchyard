"""Semantic cache guards against the E10 near-miss pairs (an acceptance check of M9)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from support.requests import request, user
from switchyard.cache.guards import compare, signature
from switchyard.cache.responses import (
    ExactCache,
    SemanticCache,
    SemanticEntry,
    exact_key,
    repeatable,
    semantic_scope,
)
from switchyard.core.types import (
    CanonicalResponse,
    GenerationParams,
    Message,
    TextPart,
    ToolSpec,
    Usage,
)
from switchyard.evals.synth.near_miss import pairs
from switchyard.routing.embed import HashEmbedder

EMB = HashEmbedder()


def response(text: str) -> CanonicalResponse:
    return CanonicalResponse(
        id="r",
        model="fake/small",
        backend_id="b",
        message=Message(role="assistant", parts=[TextPart(text=text)]),
        finish_reason="stop",
        usage=Usage(input_tokens=1, output_tokens=1),
        created=int(datetime(2026, 1, 1, tzinfo=UTC).timestamp()),
    )


def entry(text: str) -> SemanticEntry:
    return SemanticEntry("req-1", text, EMB.embed([text])[0], response("cached"), created=0.0)


def test_no_near_miss_pair_hits_even_at_zero_similarity() -> None:
    near = [p for p in pairs() if not p.should_match]
    assert len(near) >= 300
    assert {p.changed for p in near} == {"number", "ticker", "date", "city", "year", "neg"}
    for p in near:
        cache = SemanticCache(threshold=0.0)
        cache.put("scope", entry(p.first))
        hit = cache.lookup("scope", p.second, EMB.embed([p.second])[0], now=1.0)
        assert hit is None, (p.first, p.second)


def test_paraphrases_that_keep_every_detail_pass_the_guards() -> None:
    same = [p for p in pairs() if p.should_match]
    assert same
    # Only the length guard of design section 9.6 may refuse a paraphrase that
    # keeps every number, name and negation.
    refused = {compare(p.first, p.second) for p in same} - {None}
    assert refused <= {"length"}
    assert sum(compare(p.first, p.second) is None for p in same) > len(same) / 2


def test_each_guard_catches_its_own_difference() -> None:
    assert compare("Price of AAPL today?", "Price of MSFT today?") == "tickers"
    assert compare("Convert 100 dollars", "Convert 150 dollars") == "numbers"
    assert compare("Report from 2026-03-31", "Report from 2026-06-30") in {"dates", "numbers"}
    assert compare("Is it open?", "Is it not open?") == "negations"
    assert compare("See https://a.test/x", "See https://a.test/y") == "urls"
    assert compare('Find "blue car"', 'Find "red car"') == "quotes"
    assert compare("Hi", "Hi there friend, how are you today") == "length"
    assert compare("Paris is big?", "Rome is big?") == "entities"
    assert compare("What is up?", "What is up?") is None
    assert "Paris" in signature("Paris is lovely").entities


def test_the_semantic_cache_respects_threshold_lifetime_and_scope() -> None:
    cache = SemanticCache(threshold=0.97, ttl_s=10, per_scope=2)
    cache.put("s", entry("What is the capital of France?"))
    vec = EMB.embed(["What is the capital of France?"])[0]
    hit = cache.lookup("s", "What is the capital of France?", vec, now=1.0)
    assert hit is not None
    assert hit.similarity > 0.99
    assert cache.lookup("s", "What is the capital of France?", vec, now=100.0) is None
    assert cache.lookup("other", "What is the capital of France?", vec, now=1.0) is None
    far = EMB.embed(["Write a poem about rivers"])[0]
    assert cache.lookup("s", "Write a poem about rivers", far, now=1.0) is None
    for text in ("a", "b", "c"):
        cache.put("s", entry(text))
    assert len(cache._scopes["s"]) == 2


def test_exact_keys_and_scopes() -> None:
    base = request(user("hello"), params=GenerationParams(temperature=0))
    assert exact_key(base, "p") == exact_key(
        request(user("hello"), params=GenerationParams(temperature=0)), "p"
    )
    assert exact_key(base, "p") != exact_key(base, "q")
    assert repeatable(base)
    assert repeatable(request(params=GenerationParams(seed=3)))
    assert not repeatable(request(params=GenerationParams(temperature=0.7)))
    cache = ExactCache(ttl_s=5, max_entries=1)
    cache.put("k", response("x"), now=0.0)
    assert cache.get("k", now=1.0) is not None
    assert cache.get("k", now=10.0) is None
    cache.put("k2", response("y"), now=0.0)
    assert cache.get("k", now=1.0) is None
    assert semantic_scope(request(user("hi"), tools=[ToolSpec(name="f")]), "fam") is None
    first = semantic_scope(request(user("hi")), "fam")
    assert first is not None
    assert first == semantic_scope(request(user("hi again")), "fam")
    assert semantic_scope(request(user("hi")), "other") != first
    assert np.isclose(float(EMB.embed(["x"])[0] @ EMB.embed(["x"])[0]), 1.0)
