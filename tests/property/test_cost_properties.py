"""Properties every price in the catalog must give the cost formula (design section 8.3).

A cost is never negative, it never falls when any token count grows, and a
cache hit never makes a call dearer, because every read multiplier is at
most 1 and every price tier above a threshold costs at least as much as the
one below it. Splitting nanodollars over shares always adds up exactly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hypothesis import given
from hypothesis import strategies as st

from support.catalog import entry
from switchyard.cost.accounting import allocate_fixed_cost
from switchyard.cost.catalog import CatalogEntry, load_catalog
from switchyard.cost.estimate import api_cost
from switchyard.cost.money import apportion

ROOT = Path(__file__).resolve().parents[2]
PRICED = [
    e for e in load_catalog(ROOT / "catalog" / "models.yaml").entries.values() if e.price.priced
]

prices = st.integers(0, 100_000).map(lambda cents: cents / 1000)


@st.composite
def entries(draw: Any) -> CatalogEntry:
    base_in, base_out = draw(prices), draw(prices)
    tiers: list[dict[str, Any]] = []
    if draw(st.booleans()):
        tiers.append(
            {
                "above_input_tokens": draw(st.integers(1, 300_000)),
                "input_per_mtok": base_in + draw(prices),
                "output_per_mtok": base_out + draw(prices),
            }
        )
    writes = {"5m": 1 + draw(prices) / 100, "1h": 1 + draw(prices) / 100}
    read = draw(st.integers(0, 100)) / 100
    return entry(
        input_per_mtok=base_in,
        output_per_mtok=base_out,
        tiers=tiers,
        cache={"mode": "explicit", "read_multiplier": read, "write_multipliers": writes},
    )


counts = st.integers(0, 400_000)
any_entry = st.one_of(entries(), st.sampled_from(PRICED))


def cost(e: CatalogEntry, uncached: int, cached: int, written: int, output: int) -> int:
    return api_cost(
        e,
        input_tokens=uncached + cached + written,
        cached_tokens=cached,
        writes={"5m": written} if written else {},
        output_tokens=output,
    ).total_nusd


@given(any_entry, counts, counts, counts, counts)
def test_cost_is_never_negative(e: CatalogEntry, u: int, c: int, w: int, o: int) -> None:
    assert cost(e, u, c, w, o) >= 0


@given(any_entry, counts, counts, counts, counts, st.integers(1, 50_000), st.integers(0, 3))
def test_cost_never_falls_when_a_count_grows(
    e: CatalogEntry, u: int, c: int, w: int, o: int, more: int, which: int
) -> None:
    grown = [u, c, w, o]
    grown[which] += more
    assert cost(e, *grown) >= cost(e, u, c, w, o)


@given(any_entry, counts, counts, counts)
def test_a_cache_hit_never_makes_a_call_dearer(
    e: CatalogEntry, total: int, hit: int, o: int
) -> None:
    hit = min(hit, total)
    assert cost(e, total - hit, hit, 0, o) <= cost(e, total, 0, 0, o)


@given(
    st.integers(0, 10**15),
    st.dictionaries(st.text(min_size=1, max_size=4), st.floats(0, 1e6), max_size=12),
)
def test_apportioned_nanodollars_add_up_exactly(total: int, weights: dict[str, float]) -> None:
    parts = apportion(total, weights)
    assert set(parts) == set(weights)
    assert all(p >= 0 for p in parts.values())
    whole = sum(w for w in weights.values() if w > 0)
    if whole > 0:
        assert sum(parts.values()) == total
        for k, w in weights.items():
            assert abs(parts[k] - total * w / whole) <= 1 + total * 1e-12
    else:
        assert sum(parts.values()) == 0


@given(
    st.integers(0, 10**13),
    st.dictionaries(st.text(min_size=1, max_size=4), st.floats(0, 3600), max_size=12),
    st.floats(0.001, 7200),
)
def test_fixed_gpu_cost_is_fully_allocated(
    total: int, used: dict[str, float], capacity: float
) -> None:
    assert allocate_fixed_cost(total, used, capacity_s=capacity).total_nusd == total
