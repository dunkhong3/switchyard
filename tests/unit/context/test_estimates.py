from __future__ import annotations

import pytest

from support.requests import request, user
from switchyard.context.estimates import (
    Calibrator,
    TokenizerRegistry,
    TokenizerSpecLike,
    default_factory,
    with_margin,
)
from switchyard.context.tokenizers import HeuristicCounter, TokenCounter, TokenizerUnavailable
from switchyard.core.types import CanonicalRequest


class Counting:
    """A counter that reports a fixed count and remembers how often it was asked."""

    def __init__(self, count: int, *, exact: bool = False, name: str = "counting") -> None:
        self.count, self.exact, self.name, self.calls = count, exact, name, 0

    def count_text(self, text: str) -> int:
        return len(text)

    def count_request(self, req: CanonicalRequest) -> int:
        self.calls += 1
        return self.count


def test_calibration_is_an_ewma_of_observed_over_estimated() -> None:
    cal = Calibrator()
    assert cal.ratio("m") == 1.0
    assert cal.observe("m", 100, 110) == pytest.approx(1.1)
    assert cal.ratio("m") == pytest.approx(0.95 + 0.05 * 1.1)
    for _ in range(400):
        cal.observe("m", 100, 120)
    assert cal.ratio("m") == pytest.approx(1.2, rel=1e-6)
    assert cal.ratio("other") == 1.0


def test_calibration_ignores_empty_observations() -> None:
    cal = Calibrator()
    assert cal.observe("m", 0, 10) == 1.0
    assert cal.observe("m", 10, 0) == 1.0
    assert "m" not in cal.ratios


def test_window_margin_is_two_percent_plus_64() -> None:
    assert with_margin(1_000) == 1_084
    assert with_margin(0) == 64
    assert with_margin(100, ratio=0.1, extra=0) == 110


def test_inexact_estimates_are_calibrated_and_exact_ones_are_not() -> None:
    inexact = Counting(100)
    exact = Counting(100, exact=True, name="exact")
    counters: dict[str, TokenCounter] = {"a": inexact, "b": exact}
    reg = TokenizerRegistry(specs={}, counters=counters)
    req = request(user("hello"))
    assert reg.estimate("a", req) == 100
    assert reg.observe("a", req, 200) == pytest.approx(2.0)
    assert reg.estimate("a", req) == 105
    reg.observe("b", req, 200)
    assert reg.estimate("b", req) == 100


def test_each_prompt_is_counted_once_per_tokenizer() -> None:
    counter = Counting(42)
    reg = TokenizerRegistry(specs={}, counters={"a": counter})
    req = request(user("hello"))
    for _ in range(5):
        reg.estimate("a", req)
    reg.observe("a", req, 40)
    assert counter.calls == 1
    reg.estimate("a", request(user("something else")))
    assert counter.calls == 2


def test_a_tokenizer_that_cannot_load_falls_back_to_the_heuristic() -> None:
    def broken(spec: TokenizerSpecLike) -> TokenCounter:
        raise TokenizerUnavailable("offline")

    reg = TokenizerRegistry(
        specs={"m": TokenizerSpecLike(kind="hf", name="org/model", chars_per_token=3.0)},
        factory=broken,
    )
    counter = reg.counter("m")
    assert isinstance(counter, HeuristicCounter)
    assert counter.chars_per_token == 3.0
    assert reg.fallbacks == {"m": "offline"}
    assert reg.counter("m") is counter


def test_default_factory_picks_by_kind() -> None:
    assert isinstance(default_factory(TokenizerSpecLike()), HeuristicCounter)
    assert isinstance(default_factory(TokenizerSpecLike(kind="hf")), HeuristicCounter)
    heuristic = default_factory(TokenizerSpecLike(chars_per_token=3.5))
    assert isinstance(heuristic, HeuristicCounter)
    assert heuristic.chars_per_token == 3.5
    with pytest.raises(TokenizerUnavailable):
        default_factory(TokenizerSpecLike(kind="hf", name="switchyard-tests/missing"))
