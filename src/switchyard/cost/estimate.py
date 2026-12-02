"""Cost of a request, for API models and for local GPUs (design sections 8.3 and 8.4).

An API call's cost splits its input into tokens read from a prompt cache,
tokens written to one and tokens that are neither, prices each at its own
multiple of the input price for the tier the prompt's size falls in, and
adds output at the output price, so the same formula serves decisions, with
predicted counts, and accounting, with real usage. A local call's decision
cost is the energy it adds plus an optional congestion price, which charges
a request for the delay it imposes on others while the GPU is busy.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal

from switchyard.core.config import PaymentConfig
from switchyard.core.types import Usage
from switchyard.cost.catalog import CatalogEntry
from switchyard.cost.money import TOKENS_PER_MTOK, usd_to_nusd

ONE = Decimal(1)
JOULES_PER_KWH = 3_600_000.0
_TTL_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


@dataclass(frozen=True)
class CostBreakdown:
    """One call's cost in nanodollars, with the parts that explain it."""

    total_nusd: int
    input_nusd: int
    output_nusd: int
    cache_read_nusd: int
    cache_write_nusd: int
    uncached_input_nusd: int
    savings_nusd: int

    def as_dict(self) -> dict[str, int]:
        return {
            "total_nusd": self.total_nusd,
            "input_nusd": self.input_nusd,
            "output_nusd": self.output_nusd,
            "cache_read_nusd": self.cache_read_nusd,
            "cache_write_nusd": self.cache_write_nusd,
            "uncached_input_nusd": self.uncached_input_nusd,
            "savings_nusd": self.savings_nusd,
        }


ZERO_COST = CostBreakdown(0, 0, 0, 0, 0, 0, 0)


def ttl_seconds(label: str) -> float:
    """A TTL label such as '5m' or '12h' in seconds, where a label we cannot read sorts last."""
    match = re.fullmatch(r"(\d+)([smhd])", label.strip())
    if match is None:
        return math.inf
    return float(int(match.group(1)) * _TTL_UNITS[match.group(2)])


def ttl_keys(entry: CatalogEntry) -> tuple[str | None, str | None]:
    """The shortest and longest cache-write TTLs the catalog prices for this model, by duration."""
    keys = sorted(entry.cache.write_multipliers, key=ttl_seconds)
    if not keys:
        return None, None
    return keys[0], keys[-1]


def split_writes(entry: CatalogEntry, usage: Usage) -> dict[str, int]:
    """Assign a call's cache writes to the catalog's TTL labels, short first, long for the 1-hour share."""
    short, long = ttl_keys(entry)
    if usage.cache_write_tokens == 0:
        return {}
    if short is None or long is None:
        return {"": usage.cache_write_tokens}
    long_tokens = usage.cache_write_1h_tokens if short != long else 0
    out = {short: usage.cache_write_tokens - long_tokens}
    if long_tokens:
        out[long] = out.get(long, 0) + long_tokens
    return {k: v for k, v in out.items() if v}


def api_cost(
    entry: CatalogEntry,
    *,
    input_tokens: int,
    cached_tokens: int = 0,
    writes: dict[str, int] | None = None,
    output_tokens: int = 0,
) -> CostBreakdown:
    """Price one call exactly, with `input_tokens` counting every prompt token, cached and written included.

    An unknown read multiplier charges cached tokens at the full input price,
    and a write to a cache lifetime the catalog does not list is charged at
    the dearest write multiplier the model has, or at the plain input price
    when it has none, so a gap in the catalog can only make a cost look
    higher, never lower.
    """
    writes = writes or {}
    written = sum(writes.values())
    uncached = input_tokens - cached_tokens - written
    if uncached < 0:
        raise ValueError("cached and written tokens exceed input tokens")
    p_in, p_out = entry.price.tier_for(input_tokens)
    read_mult = entry.cache.read_multiplier if entry.cache.read_multiplier is not None else ONE
    unit = p_in / TOKENS_PER_MTOK
    uncached_usd = unit * uncached
    read_usd = unit * read_mult * cached_tokens
    known = entry.cache.write_multipliers
    dearest = max(known.values(), default=ONE)
    write_usd = sum((unit * known.get(ttl, dearest) * n for ttl, n in writes.items()), Decimal(0))
    output_usd = p_out / TOKENS_PER_MTOK * output_tokens
    full_input_usd = unit * input_tokens
    total = usd_to_nusd(uncached_usd + read_usd + write_usd + output_usd)
    input_nusd = usd_to_nusd(uncached_usd + read_usd + write_usd)
    return CostBreakdown(
        total_nusd=total,
        input_nusd=input_nusd,
        output_nusd=total - input_nusd,
        cache_read_nusd=usd_to_nusd(read_usd),
        cache_write_nusd=usd_to_nusd(write_usd),
        uncached_input_nusd=usd_to_nusd(uncached_usd),
        savings_nusd=usd_to_nusd(full_input_usd) - input_nusd,
    )


def usage_cost(entry: CatalogEntry, usage: Usage) -> CostBreakdown:
    """The accounting cost of a call from its real usage (design section 8.3)."""
    if not entry.price.priced:
        return ZERO_COST
    return api_cost(
        entry,
        input_tokens=usage.input_tokens,
        cached_tokens=usage.cached_input_tokens,
        writes=split_writes(entry, usage),
        output_tokens=usage.output_tokens,
    )


def estimate_api_cost_usd(
    entry: CatalogEntry,
    *,
    input_tokens: int,
    expected_cached: float,
    planned_writes: dict[str, int],
    expected_output: float,
) -> float:
    """The decision cost the router compares, which may use fractional expected counts."""
    cached = max(0, min(round(expected_cached), input_tokens - sum(planned_writes.values())))
    cost = api_cost(
        entry,
        input_tokens=input_tokens,
        cached_tokens=cached,
        writes=planned_writes,
        output_tokens=max(0, round(expected_output)),
    )
    return cost.total_nusd / 1e9


# Local GPUs.


@dataclass(frozen=True)
class Throughput:
    """Prefill tokens per second, and aggregate decode tokens per second at the current batch size."""

    prefill_tps: float
    decode_tps: float


def gpu_seconds(uncached_input: int, expected_output: float, throughput: Throughput) -> float:
    """GPU time a request uses, which is its prefill plus its share of a batched decode."""
    if throughput.prefill_tps <= 0 or throughput.decode_tps <= 0:
        raise ValueError("throughput must be positive")
    return uncached_input / throughput.prefill_tps + expected_output / throughput.decode_tps


def congestion_price(
    pi0: float, *, kv_usage: float, running: int, waiting: int, max_num_seqs: int
) -> float:
    """Dollars per GPU-second for the delay a request imposes, which grows as the GPU fills up."""
    if pi0 <= 0:
        return 0.0
    rho = min(0.99, max(kv_usage, (running + waiting) / max(max_num_seqs, 1)))
    return pi0 * rho / (1.0 - rho)


def local_decision_cost(
    payment: PaymentConfig,
    *,
    gpu_s: float,
    congestion: float = 0.0,
    wall_s: float = 0.0,
    cold: bool = False,
) -> float:
    """What serving a request locally changes now, by how the GPU is paid for (design section 8.4)."""
    if payment.mode == "owned":
        extra_watts = max(0.0, payment.active_watts - payment.idle_watts)
        return gpu_s * extra_watts / JOULES_PER_KWH * payment.usd_per_kwh + congestion * gpu_s
    if payment.mode == "rented_hourly":
        return congestion * gpu_s
    seconds = wall_s + (payment.cold_start_s if cold else 0.0)
    return seconds * payment.usd_per_second


def local_rates(payment: PaymentConfig, congestion: float) -> tuple[float, float]:
    """A local backend's decision price per GPU-second and per wall-clock second, which the router
    multiplies by a request's predicted GPU time and duration (design section 8.4)."""
    if payment.mode == "serverless":
        return 0.0, payment.usd_per_second
    return local_decision_cost(payment, gpu_s=1.0, congestion=congestion), 0.0


def energy_joules(gpu_s: float, payment: PaymentConfig) -> float:
    return gpu_s * max(0.0, payment.active_watts - payment.idle_watts)
