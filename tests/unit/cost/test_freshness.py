"""What `switchyard catalog check` makes of a provider's list (design section 8.2)."""

from __future__ import annotations

from datetime import date

from switchyard.cost.catalog import Catalog, CatalogEntry
from switchyard.cost.freshness import compare, old_entries


def entry(model: str, as_of: str, source: str = "https://example.test/pricing") -> CatalogEntry:
    return CatalogEntry.model_validate(
        {"model": model, "provider_family": "vendor", "as_of": as_of, "source": source}
    )


ENTRIES = {
    "large-2": entry("vendor/large-2", "2026-12-20"),
    "small-2": entry("vendor/small-2", "2026-11-30"),
}


def test_a_model_is_new_from_the_day_we_last_read_the_oldest_entry() -> None:
    listed = {
        "small-2": date(2026, 9, 14),
        "large-3-mini": date(2026, 11, 30),
        "large-3": date(2026, 12, 21),
        "large-2": date(2026, 10, 1),
        "small-1": date(2026, 2, 4),
        "image-1": date(2026, 11, 29),
    }
    found = compare(ENTRIES, listed)
    # Newest first in both, and nothing that the catalog has.
    assert list(found.new.items()) == [
        ("large-3", date(2026, 12, 21)),
        ("large-3-mini", date(2026, 11, 30)),
    ]
    assert list(found.older) == ["image-1", "small-1"]
    assert found.missing == []


def test_a_model_without_a_day_counts_as_new_because_nothing_says_otherwise() -> None:
    found = compare(ENTRIES, {"large-2": None, "small-2": None, "large-3": None})
    assert found.new == {"large-3": None}
    assert found.older == {}


def test_a_dated_copy_is_neither_new_nor_does_it_let_its_model_go_missing() -> None:
    listed = {
        "large-2": date(2026, 12, 1),
        "large-2-2026-12-01": date(2026, 12, 1),
        "small-2-20261205": date(2026, 12, 5),
        "small-3-20261205": date(2026, 12, 5),
    }
    found = compare(ENTRIES, listed)
    assert found.new == {"small-3-20261205": date(2026, 12, 5)}
    assert found.missing == []


def test_an_entry_that_the_list_no_longer_names_is_missing() -> None:
    assert compare(ENTRIES, {"large-2": date(2026, 10, 1)}).missing == ["vendor/small-2"]


def test_an_entry_is_old_when_it_was_read_over_30_days_ago() -> None:
    catalog = Catalog(
        [
            entry("vendor/a", "2026-11-24"),
            entry("vendor/b", "2026-11-23"),
            entry("vendor/c", "2026-01-24"),
            entry("fake/d", "2026-01-24", source="synthetic"),
        ],
        "v",
    )
    assert list(old_entries(catalog, date(2026, 12, 24)).items()) == [
        ("vendor/c", 334),
        ("vendor/b", 31),
    ]
