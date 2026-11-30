"""Money in integer nanodollars, which are billionths of a dollar (design section 8.1).

Every amount the ledger stores is an integer number of nanodollars, and every
computation that produces one works in `Decimal`, rounding once at the end,
so totals never drift the way sums of floating-point dollars do.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

NANO_PER_USD = Decimal(1_000_000_000)
TOKENS_PER_MTOK = Decimal(1_000_000)


def usd_to_nusd(usd: Decimal) -> int:
    """Round a dollar amount to whole nanodollars, halves away from zero."""
    return int((usd * NANO_PER_USD).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def nusd_to_usd(nusd: int) -> Decimal:
    return Decimal(nusd) / NANO_PER_USD


def format_usd(nusd: int) -> str:
    """Write nanodollars as a dollar string with nine decimals, which is exact."""
    sign = "-" if nusd < 0 else ""
    whole, frac = divmod(abs(nusd), 1_000_000_000)
    return f"{sign}{whole}.{frac:09d}"


def apportion(total: int, weights: dict[str, float]) -> dict[str, int]:
    """Split an integer total over weights so the parts add up to it exactly.

    This is the largest-remainder method, which gives each key the floor of its
    share and hands the leftover nanodollars to the largest fractions, with
    ties broken by key so the split is the same on every run.
    """
    positive = {k: w for k, w in weights.items() if w > 0}
    whole = sum(positive.values())
    if total == 0 or whole <= 0:
        return dict.fromkeys(weights, 0)
    exact = {
        k: Decimal(total) * Decimal(repr(w)) / Decimal(repr(whole)) for k, w in positive.items()
    }
    floors = {k: int(v) for k, v in exact.items()}
    leftover = total - sum(floors.values())
    order = sorted(positive, key=lambda k: (-(exact[k] - floors[k]), k))
    for k in order[:leftover]:
        floors[k] += 1
    return {k: floors.get(k, 0) for k in weights}
