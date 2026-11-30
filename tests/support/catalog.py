"""Catalog entries built in code, so cost tests never depend on today's real prices."""

from __future__ import annotations

from datetime import date
from typing import Any

from switchyard.cost.catalog import CatalogEntry


def entry(
    *,
    model: str = "fake/priced",
    input_per_mtok: float | None = 3.0,
    output_per_mtok: float | None = 15.0,
    tiers: list[dict[str, Any]] | None = None,
    cache: dict[str, Any] | None = None,
    **extra: Any,
) -> CatalogEntry:
    """A synthetic entry priced like a mid-size API model, with a 2x tier above 200K input tokens."""
    raw: dict[str, Any] = {
        "model": model,
        "provider_family": "fake",
        "as_of": date(2026, 11, 30),
        "source": "synthetic",
        "price": {
            "input_per_mtok": input_per_mtok,
            "output_per_mtok": output_per_mtok,
            "tiers": tiers
            if tiers is not None
            else [{"above_input_tokens": 200_000, "input_per_mtok": 6.0, "output_per_mtok": 22.5}],
        },
        "cache": cache
        if cache is not None
        else {
            "mode": "explicit",
            "read_multiplier": 0.1,
            "write_multipliers": {"1h": 2.0, "5m": 1.25},
        },
        **extra,
    }
    return CatalogEntry.model_validate(raw)
