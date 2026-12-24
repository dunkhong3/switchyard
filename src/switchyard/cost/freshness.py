"""What has changed at the providers since the catalog was last read (design section 8.2).

A provider's list gives each model's name and mostly the day on which it was
made or released, but never a price, so this can say that a model is new or
gone and not what it costs, and a person reads the provider's pages for that.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

from switchyard.cost.catalog import Catalog, CatalogEntry

# How long after a page was last read an entry counts as old.
MAX_AGE_DAYS = 30
# What ends the name of a dated copy of a model, such as gpt-6.1-terra-2026-10-15, which is the
# same model under a name whose meaning never moves.
SNAPSHOT = re.compile(r"-(?:\d{4}-\d{2}-\d{2}|\d{8})$")


@dataclass(frozen=True, slots=True)
class ListFindings:
    """How one provider's list differs from the catalog's entries for that provider."""

    # Models that the catalog lacks, newest first, each with its day when the list gives one.
    new: dict[str, date | None]
    # Models that the catalog lacks too, but that were made before we last read the pages, newest
    # first, because one of them may have come out since.
    older: dict[str, date | None]
    # The catalog IDs of the entries whose model the list no longer names.
    missing: list[str]


def compare(entries: Mapping[str, CatalogEntry], listed: Mapping[str, date | None]) -> ListFindings:
    """Compare a provider's list with our entries, which are keyed by the names it knows them by.

    A model is new from the day on which we last read the oldest of the entries, and also when
    the list gives no day, because then nothing says that it is not."""
    aliases = {SNAPSHOT.sub("", name) for name in listed}
    read = min((entry.as_of for entry in entries.values()), default=date.min)
    newest_first = sorted(listed.items(), key=lambda m: m[1] or date.max, reverse=True)
    unknown = {
        name: day
        for name, day in newest_first
        if name not in entries and SNAPSHOT.sub("", name) not in entries
    }
    new = {name: day for name, day in unknown.items() if day is None or day >= read}
    return ListFindings(
        new=new,
        older={name: day for name, day in unknown.items() if name not in new},
        missing=[e.model for n, e in entries.items() if n not in listed and n not in aliases],
    )


def old_entries(catalog: Catalog, today: date) -> dict[str, int]:
    """The days since each entry was read, for those read over `MAX_AGE_DAYS` ago, oldest first."""
    ages = {
        model: (today - entry.as_of).days
        for model, entry in catalog.entries.items()
        if not entry.synthetic
    }
    old = {model: days for model, days in ages.items() if days > MAX_AGE_DAYS}
    return dict(sorted(old.items(), key=lambda m: -m[1]))
