from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from switchyard.core.errors import ConfigError
from switchyard.cost.catalog import load_catalog, parse_catalog

ROOT = Path(__file__).resolve().parents[3]

ENTRY = """
- model: vendor/m
  provider_family: vendor
  as_of: 2026-11-30
  source: https://example.test/pricing
  price: {input_per_mtok: 0.075, output_per_mtok: 0.3, tiers: [{above_input_tokens: 200000, input_per_mtok: 0.15, output_per_mtok: 0.6}]}
  cache: {mode: explicit, read_multiplier: 0.1, write_multipliers: {"5m": 1.25}}
  quality_prior: {code: 0.8}
  output_tokens_prior: {default: 300}
"""


LATER = "  price_from:\n    2027-01-01: {input_per_mtok: 0.15, output_per_mtok: 0.6}\n"
DATED = ENTRY.replace("  cache:", LATER + "  cache:")
NEW_YEAR = date(2027, 1, 1)


def test_committed_catalog_has_both_synthetic_fakes() -> None:
    catalog = load_catalog(ROOT / "catalog" / "models.yaml")
    small, large = catalog.get("fake/small"), catalog.get("fake/large")
    assert small is not None
    assert large is not None
    assert small.synthetic
    assert large.price.input_per_mtok == Decimal("3.0")
    assert large.capabilities.prompt_cache == "explicit"
    assert "fake/small" in catalog
    assert len(catalog.version) == 12


def test_prices_are_exact_decimals_and_tiers_pick_by_size() -> None:
    entry = parse_catalog(ENTRY).entries["vendor/m"]
    assert entry.price.input_per_mtok == Decimal("0.075")
    assert entry.price.tier_for(1000) == (Decimal("0.075"), Decimal("0.3"))
    assert entry.price.tier_for(300_000) == (Decimal("0.15"), Decimal("0.6"))
    assert entry.cache.write_multipliers["5m"] == Decimal("1.25")
    assert entry.quality_for("code") == 0.8
    assert entry.quality_for("chat", global_prior=0.6) == 0.6
    assert entry.output_tokens_for("chat") == 300
    assert not entry.synthetic


def test_a_price_that_starts_on_a_date_counts_from_that_day_on() -> None:
    before = parse_catalog(DATED, date(2026, 12, 31))
    price = before.entries["vendor/m"].price
    assert price.tier_for(1000) == (Decimal("0.075"), Decimal("0.3"))
    assert before.next_change == NEW_YEAR
    for day in (NEW_YEAR, date(2027, 6, 1)):
        after = parse_catalog(DATED, day)
        price = after.entries["vendor/m"].price
        # The whole price is replaced, so the old one's long-context tier goes too.
        assert price.tier_for(1000) == price.tier_for(300_000) == (Decimal("0.15"), Decimal("0.6"))
        assert after.next_change is None


def test_the_last_of_several_dated_prices_to_have_started_counts() -> None:
    third = "    2027-03-01: {input_per_mtok: 0.05, output_per_mtok: 0.2}\n"
    text = DATED.replace(LATER, LATER.replace("price_from:\n", "price_from:\n" + third))
    prices = {
        day: parse_catalog(text, day).entries["vendor/m"].price.input_per_mtok
        for day in (date(2026, 12, 31), date(2027, 2, 28), date(2027, 3, 1))
    }
    assert list(prices.values()) == [Decimal("0.075"), Decimal("0.15"), Decimal("0.05")]
    assert parse_catalog(text, NEW_YEAR).next_change == date(2027, 3, 1)


def test_a_price_change_gives_the_same_file_another_version_from_its_day_on() -> None:
    versions = [
        parse_catalog(DATED, day).version
        for day in (date(2026, 11, 30), date(2026, 12, 31), NEW_YEAR, date(2027, 6, 1))
    ]
    assert versions[0] == versions[1] != versions[2] == versions[3]
    # Without a dated price the version depends on the text alone, as it always has.
    assert parse_catalog(ENTRY, NEW_YEAR).version == parse_catalog(ENTRY).version


def test_gemini_3_8_flash_costs_twice_as_much_from_2027() -> None:
    old, new = (
        load_catalog(ROOT / "catalog" / "models.yaml", day).entries["gemini/gemini-3.8-flash"]
        for day in (date(2026, 12, 31), NEW_YEAR)
    )
    assert old.price.tier_for(1000) == (Decimal("0.75"), Decimal("3.75"))
    assert new.price.tier_for(1000) == (Decimal("1.5"), Decimal("7.5"))


@pytest.mark.parametrize(
    ("model", "dollars"),
    [
        (
            "anthropic/claude-opus-5-6",
            {"in": "4", "out": "20", "read": "0.20", "5m": "5", "1h": "8"},
        ),
        (
            "anthropic/claude-sonnet-5-6",
            {"in": "2", "out": "10", "read": "0.10", "5m": "2.50", "1h": "4"},
        ),
        (
            "openai/gpt-6.3-astra",
            {"in": "8", "out": "40", "read": "0.40", "30m": "10", "12h": "20"},
        ),
    ],
)
def test_the_models_of_december_cost_what_their_pages_say(
    model: str, dollars: dict[str, str]
) -> None:
    # The pages state every price in dollars, while an entry holds the cache's as multiples.
    entry = load_catalog(ROOT / "catalog" / "models.yaml").entries[model]
    fresh, out = entry.price.tier_for(1000)
    found = {"in": fresh, "out": out, "read": fresh * entry.cache.read_multiplier}
    found |= {ttl: fresh * times for ttl, times in entry.cache.write_multipliers.items()}
    assert found == {name: Decimal(price) for name, price in dollars.items()}


def test_unpriced_model_reports_it() -> None:
    entry = parse_catalog(
        ENTRY.replace("price: {input_per_mtok: 0.075", "price: {input_per_mtok: null")
    ).entries["vendor/m"]
    assert not entry.price.priced
    with pytest.raises(ValueError, match="unpriced"):
        entry.price.tier_for(10)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (ENTRY.replace("source: https://example.test/pricing", "source: synthetic"), "only fakes"),
        (ENTRY.replace("vendor/m", "fake/m"), "must be synthetic"),
        (
            ENTRY.replace(
                "  quality_prior", "  capabilities: {prompt_cache: none}\n  quality_prior"
            ),
            "derived",
        ),
        (DATED.replace(", output_per_mtok: 0.6}\n  cache", "}\n  cache"), "both input and output"),
        (ENTRY + ENTRY, "twice"),
        ("{not: a list}", "list"),
        ("- 3\n", "invalid"),
    ],
)
def test_invalid_catalogs_fail_loudly(text: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        parse_catalog(text)


def test_overrides_and_missing_file(tmp_path: Path) -> None:
    catalog = parse_catalog(ENTRY)
    entry = catalog.with_overrides("vendor/m", {"context_window": 32768})
    assert entry.capabilities.context_window == 32768
    assert catalog.with_overrides("vendor/m", {}) is catalog.entries["vendor/m"]
    with pytest.raises(ConfigError):
        load_catalog(tmp_path / "missing.yaml")


def test_every_latency_prior_of_a_hosted_model_is_the_one_we_published() -> None:
    summary = json.loads((ROOT / "docs/results/latency/summary.json").read_text())
    published = {
        row["model"]: {name: float(round(value)) for name, value in row["latency_prior"].items()}
        for row in summary["metrics"]["models"]
    }
    catalog = load_catalog(ROOT / "catalog/models.yaml")
    held = {
        e.model: e.latency_prior.model_dump()
        for e in catalog.entries.values()
        if e.provider_family != "fake" and e.latency_prior.ttft_ms_p50 is not None
    }
    assert held == published
