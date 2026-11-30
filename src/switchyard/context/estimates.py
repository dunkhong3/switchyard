"""Token estimates per candidate model, corrected by calibration (design section 9.1).

The registry builds each model's counter from its catalog entry on first
use, and every estimate is multiplied by a calibration ratio, which is an
exponentially weighted average, with weight 0.05, of the input tokens the
provider reported over the tokens we estimated. Window checks add a safety
margin of 2% plus 64 tokens on top, so a slightly low estimate cannot push a
request past a model's context window.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal

from switchyard.context.tokenizers import (
    CountCache,
    HeuristicCounter,
    HFTemplateCounter,
    TiktokenCounter,
    TokenCounter,
    TokenizerUnavailable,
    request_hash,
)
from switchyard.core.types import CanonicalRequest

EWMA_ALPHA = 0.05


@dataclass(frozen=True)
class TokenizerSpecLike:
    """The tokenizer fields of a catalog entry, which is all the registry needs to know."""

    kind: str = "heuristic"
    name: str | None = None
    revision: str | None = None
    chars_per_token: float | None = None


@dataclass
class Calibrator:
    alpha: float = EWMA_ALPHA
    ratios: dict[str, float] = field(default_factory=lambda: dict[str, float]())

    def observe(self, model: str, estimated: int, observed: int) -> float:
        """Fold one observation in and return its ratio, which metrics record as the estimate's error."""
        if estimated <= 0 or observed <= 0:
            return 1.0
        ratio = observed / estimated
        current = self.ratios.get(model, 1.0)
        self.ratios[model] = (1 - self.alpha) * current + self.alpha * ratio
        return ratio

    def ratio(self, model: str) -> float:
        return self.ratios.get(model, 1.0)


def with_margin(tokens: int, ratio: float = 0.02, extra: int = 64) -> int:
    """The count a window check uses, which is the estimate plus 2% plus 64 tokens by default.

    The percentage is worked out in `Decimal`, because in binary floating
    point 100 x 1.1 is a little above 110 and would round up to 111.
    """
    return tokens + math.ceil(Decimal(tokens) * Decimal(repr(ratio))) + extra


CounterFactory = Callable[[TokenizerSpecLike], TokenCounter]


def default_factory(spec: TokenizerSpecLike) -> TokenCounter:
    if spec.kind == "hf" and spec.name:
        return HFTemplateCounter.from_hub(spec.name, spec.revision)
    if spec.kind == "tiktoken" and spec.name:
        return TiktokenCounter(spec.name)
    return HeuristicCounter(spec.chars_per_token or 4.0)


@dataclass
class TokenizerRegistry:
    specs: dict[str, TokenizerSpecLike]
    factory: CounterFactory = default_factory
    calibrator: Calibrator = field(default_factory=Calibrator)
    cache: CountCache = field(default_factory=CountCache)
    counters: dict[str, TokenCounter] = field(default_factory=lambda: dict[str, TokenCounter]())
    fallbacks: dict[str, str] = field(default_factory=lambda: dict[str, str]())

    def counter(self, model: str) -> TokenCounter:
        counter = self.counters.get(model)
        if counter is None:
            spec = self.specs.get(model, TokenizerSpecLike())
            try:
                counter = self.factory(spec)
            except TokenizerUnavailable as exc:
                self.fallbacks[model] = str(exc)
                counter = HeuristicCounter(spec.chars_per_token or 4.0)
            self.counters[model] = counter
        return counter

    def raw_count(self, model: str, req: CanonicalRequest) -> int:
        counter = self.counter(model)
        key = (counter.name, request_hash(req))
        cached = self.cache.get(key)
        if cached is None:
            cached = counter.count_request(req)
            self.cache.put(key, cached)
        return cached

    def estimate(self, model: str, req: CanonicalRequest) -> int:
        """Input tokens for a model, exact for exact counters and calibrated for the rest."""
        raw = self.raw_count(model, req)
        if self.counter(model).exact:
            return raw
        return math.ceil(raw * self.calibrator.ratio(model))

    def observe(self, model: str, req: CanonicalRequest, observed_input: int) -> float:
        return self.calibrator.observe(model, self.raw_count(model, req), observed_input)
