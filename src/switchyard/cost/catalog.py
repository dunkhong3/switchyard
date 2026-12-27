"""The model catalog, which holds facts about each model (design section 8.2).

Each entry carries its own `as_of` date and `source`, and a field its source
does not state is null, which means unknown and is never guessed. Prices are
kept as `Decimal` dollars per million tokens, so the cost engine can work in
exact nanodollars. The `prompt_cache` capability is derived from the cache
rules and may not be written by hand, so the two can never disagree. A price
that a provider has announced for a later day stands in `price_from` under
that day, and whoever loads the catalog on or after it gets the new price.
"""

from __future__ import annotations

import hashlib
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, Self, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from switchyard.core.clock import SystemClock
from switchyard.core.errors import ConfigError
from switchyard.core.types import ModelCapabilities


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TokenizerSpec(_Strict):
    kind: Literal["hf", "tiktoken", "heuristic"] = "heuristic"
    name: str | None = None
    revision: str | None = None
    exact_count: str | None = None
    chars_per_token: float | None = None


class PriceTier(_Strict):
    above_input_tokens: int
    input_per_mtok: Decimal
    output_per_mtok: Decimal


class Price(_Strict):
    input_per_mtok: Decimal | None = None
    output_per_mtok: Decimal | None = None
    tiers: list[PriceTier] = Field(default_factory=lambda: list[PriceTier]())
    batch_discount: Decimal | None = None
    reasoning_billed_as: Literal["output"] = "output"

    @field_validator("input_per_mtok", "output_per_mtok", "batch_discount", mode="before")
    @classmethod
    def _exact_decimal(cls, value: Any) -> Any:
        # YAML gives floats, and str() of a float is its shortest exact
        # spelling, so this keeps 0.075 as 0.075 rather than its binary error.
        return Decimal(str(value)) if isinstance(value, float | int) else value

    @property
    def priced(self) -> bool:
        return self.input_per_mtok is not None and self.output_per_mtok is not None

    def tier_for(self, input_tokens: int) -> tuple[Decimal, Decimal]:
        """Return the (input, output) price per million tokens for a prompt of this size."""
        if self.input_per_mtok is None or self.output_per_mtok is None:
            raise ValueError("unpriced model")
        chosen = (self.input_per_mtok, self.output_per_mtok)
        for tier in sorted(self.tiers, key=lambda t: t.above_input_tokens):
            if input_tokens > tier.above_input_tokens:
                chosen = (tier.input_per_mtok, tier.output_per_mtok)
        return chosen


class CacheRules(_Strict):
    mode: Literal["none", "automatic", "explicit"] = "none"
    read_multiplier: Decimal | None = None
    write_multipliers: dict[str, Decimal] = Field(default_factory=lambda: dict[str, Decimal]())
    min_cacheable_tokens: int | None = None
    max_breakpoints: int | None = None

    @field_validator("read_multiplier", mode="before")
    @classmethod
    def _exact_read(cls, value: Any) -> Any:
        return Decimal(str(value)) if isinstance(value, float | int) else value

    @field_validator("write_multipliers", mode="before")
    @classmethod
    def _exact_writes(cls, value: Any) -> Any:
        if isinstance(value, dict):
            items = cast(dict[str, Any], value)
            return {
                k: Decimal(str(v)) if isinstance(v, float | int) else v for k, v in items.items()
            }
        return value


class LatencyPrior(_Strict):
    ttft_ms_p50: float | None = None
    output_tps_p50: float | None = None


class CatalogEntry(_Strict):
    model: str
    provider_family: str
    as_of: date
    source: str
    tokenizer: TokenizerSpec = Field(default_factory=TokenizerSpec)
    capabilities: ModelCapabilities = Field(default_factory=ModelCapabilities)
    price: Price = Field(default_factory=Price)
    # Each replaces the whole of `price` from its day on, which is counted in UTC.
    price_from: dict[date, Price] = Field(default_factory=lambda: dict[date, Price]())
    cache: CacheRules = Field(default_factory=CacheRules)
    quality_prior: dict[str, float] = Field(default_factory=lambda: dict[str, float]())
    latency_prior: LatencyPrior = Field(default_factory=LatencyPrior)
    output_tokens_prior: dict[str, int] = Field(default_factory=lambda: dict[str, int]())
    beta_headers: list[str] = Field(default_factory=lambda: list[str]())
    data_policy: str | None = None
    # No run of ours has called the model, so its priors are a guess, and `config init` leaves it
    # out when its provider has a model that one has.
    unmeasured: bool = False
    notes: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _prompt_cache_is_derived(cls, data: Any) -> Any:
        if isinstance(data, dict):
            raw = cast(dict[str, Any], data)
            caps = cast(dict[str, Any], raw.get("capabilities") or {})
            if "prompt_cache" in caps:
                raise ValueError("capabilities.prompt_cache is derived from cache.mode")
            mode = cast(dict[str, Any], raw.get("cache") or {}).get("mode", "none")
            raw = {**raw, "capabilities": {**caps, "prompt_cache": mode}}
            return raw
        return data

    @model_validator(mode="after")
    def _synthetic_only_for_fakes(self) -> Self:
        if self.source == "synthetic" and not self.model.startswith("fake/"):
            raise ValueError(f"{self.model} is marked source: synthetic, which only fakes may be")
        if self.model.startswith("fake/") and self.source != "synthetic":
            raise ValueError(f"{self.model} is a fake, so its source must be synthetic")
        return self

    @model_validator(mode="after")
    def _later_prices_are_whole(self) -> Self:
        for day, price in self.price_from.items():
            if not price.priced:
                raise ValueError(f"the price from {day} must state both input and output")
        return self

    @property
    def synthetic(self) -> bool:
        return self.source == "synthetic"

    def on(self, day: date) -> CatalogEntry:
        """This entry with the price that is in force on a day."""
        started = [d for d in self.price_from if d <= day]
        if not started:
            return self
        return self.model_copy(update={"price": self.price_from[max(started)]})

    def quality_for(self, task: str, global_prior: float = 0.7) -> float:
        return self.quality_prior.get(task, self.quality_prior.get("default", global_prior))

    def output_tokens_for(self, task: str, fallback: int = 256) -> int:
        return self.output_tokens_prior.get(task, self.output_tokens_prior.get("default", fallback))


class Catalog:
    """All catalog entries, keyed by catalog ID, with the version they were loaded at and the
    day on which the next of their prices changes, if one is known."""

    def __init__(
        self, entries: list[CatalogEntry], version: str, next_change: date | None = None
    ) -> None:
        self.entries: dict[str, CatalogEntry] = {}
        for entry in entries:
            if entry.model in self.entries:
                raise ConfigError(f"catalog lists {entry.model} twice", key=entry.model)
            self.entries[entry.model] = entry
        self.version = version
        self.next_change = next_change

    def get(self, model: str) -> CatalogEntry | None:
        return self.entries.get(model)

    def __contains__(self, model: object) -> bool:
        return model in self.entries

    def with_overrides(self, model: str, overrides: dict[str, Any]) -> CatalogEntry:
        """Apply a deployment's capability overrides, such as a local model's context window."""
        entry = self.entries[model]
        if not overrides:
            return entry
        caps = entry.capabilities.model_copy(update=overrides)
        return entry.model_copy(update={"capabilities": caps})


def parse_catalog(text: str, today: date | None = None) -> Catalog:
    """Read a catalog with every price as it stands today, or on the given day."""
    day = today or SystemClock().now().date()
    raw: Any = yaml.safe_load(text) or []
    if not isinstance(raw, list):
        raise ConfigError("the catalog must be a list of model entries")
    entries: list[CatalogEntry] = []
    for idx, item in enumerate(cast(list[Any], raw)):
        try:
            entries.append(CatalogEntry.model_validate(item))
        except ValidationError as exc:
            name = cast(dict[str, Any], item).get("model", idx) if isinstance(item, dict) else idx
            raise ConfigError(f"catalog entry {name} is invalid: {exc}", key=str(name)) from exc
    changes = sorted({d for entry in entries for d in entry.price_from})
    # A price that has changed gives the same file another version, so the ledger still names
    # the prices each request was priced with, and a running gateway sees that it has old ones.
    in_force = [str(d) for d in changes if d <= day]
    version = hashlib.sha256("\n".join([text, *in_force]).encode()).hexdigest()[:12]
    next_change = next((d for d in changes if d > day), None)
    return Catalog([entry.on(day) for entry in entries], version, next_change)


def load_catalog(path: str | Path, today: date | None = None) -> Catalog:
    file = Path(path)
    if not file.is_file():
        raise ConfigError(f"catalog file {file} does not exist", key=str(file))
    return parse_catalog(file.read_text(), today)
