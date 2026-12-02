"""Known-answer costs, worked out by hand from the prices in `support.catalog.entry`.

That entry charges $3 per million input tokens and $15 per million output
tokens, $6 and $22.50 above 200K input tokens, reads at 0.1x, and writes at
1.25x for five minutes and 2x for an hour.
"""

from __future__ import annotations

import math

import pytest

from support.catalog import entry
from switchyard.core.config import PaymentConfig
from switchyard.core.types import Usage
from switchyard.cost.estimate import (
    ZERO_COST,
    Throughput,
    api_cost,
    congestion_price,
    energy_joules,
    estimate_api_cost_usd,
    gpu_seconds,
    local_decision_cost,
    split_writes,
    ttl_keys,
    ttl_seconds,
    usage_cost,
)

E = entry()


def test_plain_input_and_output() -> None:
    cost = api_cost(E, input_tokens=10_000, output_tokens=2_000)
    # 10,000 x $3/M = $0.03 and 2,000 x $15/M = $0.03.
    assert cost.total_nusd == 60_000_000
    assert cost.input_nusd == 30_000_000
    assert cost.output_nusd == 30_000_000
    assert cost.savings_nusd == 0


def test_five_minute_writes_cost_a_quarter_more() -> None:
    cost = api_cost(E, input_tokens=10_000, writes={"5m": 8_000})
    # 2,000 uncached x $3/M = $0.006, and 8,000 written x $3/M x 1.25 = $0.03.
    assert cost.total_nusd == 36_000_000
    assert cost.cache_write_nusd == 30_000_000
    assert cost.uncached_input_nusd == 6_000_000
    # Writing costs more than not caching at all, so the saving is negative.
    assert cost.savings_nusd == -6_000_000


def test_one_hour_writes_cost_double() -> None:
    cost = api_cost(E, input_tokens=10_000, writes={"1h": 8_000})
    assert cost.total_nusd == 6_000_000 + 48_000_000


def test_reads_cost_a_tenth_and_count_as_savings() -> None:
    cost = api_cost(E, input_tokens=10_000, cached_tokens=8_000, output_tokens=1_000)
    # $0.006 uncached, 8,000 x $3/M x 0.1 = $0.0024 read and $0.015 output.
    assert cost.total_nusd == 23_400_000
    assert cost.cache_read_nusd == 2_400_000
    assert cost.savings_nusd == 30_000_000 - 8_400_000


def test_the_tier_is_chosen_by_total_input_strictly_above_its_threshold() -> None:
    above = api_cost(E, input_tokens=250_000, output_tokens=1_000)
    assert above.total_nusd == 1_500_000_000 + 22_500_000
    at = api_cost(E, input_tokens=200_000)
    assert at.total_nusd == 600_000_000
    cached_above = api_cost(E, input_tokens=250_000, cached_tokens=240_000)
    # The tier price applies to cached tokens too, so 240,000 x $6/M x 0.1.
    assert cached_above.cache_read_nusd == 144_000_000


def test_gaps_in_the_catalog_can_only_raise_a_cost() -> None:
    no_cache = entry(cache={"mode": "none"})
    assert api_cost(no_cache, input_tokens=10_000, cached_tokens=8_000).total_nusd == 30_000_000
    # A lifetime the catalog does not list is charged like its dearest one, 2x here.
    unknown_ttl = api_cost(E, input_tokens=10_000, writes={"24h": 8_000})
    assert unknown_ttl.total_nusd == 6_000_000 + 48_000_000
    no_writes_priced = entry(cache={"mode": "automatic", "read_multiplier": 0.1})
    assert (
        api_cost(no_writes_priced, input_tokens=10_000, writes={"": 8_000}).total_nusd == 30_000_000
    )


def test_one_rounding_at_the_end() -> None:
    tiny = entry(input_per_mtok=0.0015, output_per_mtok=0.0015, tiers=[])
    # One token at $0.0015/M is 1.5 nanodollars, which rounds half up to 2.
    assert api_cost(tiny, input_tokens=1).total_nusd == 2
    assert api_cost(tiny, input_tokens=3).total_nusd == 5


def test_more_cached_and_written_than_input_is_refused() -> None:
    with pytest.raises(ValueError, match="exceed"):
        api_cost(E, input_tokens=100, cached_tokens=80, writes={"5m": 30})


def test_breakdown_as_dict_has_every_part() -> None:
    parts = api_cost(E, input_tokens=10, output_tokens=1).as_dict()
    assert set(parts) == {
        "total_nusd",
        "input_nusd",
        "output_nusd",
        "cache_read_nusd",
        "cache_write_nusd",
        "uncached_input_nusd",
        "savings_nusd",
    }


def test_ttl_labels_sort_by_duration_not_by_catalog_order() -> None:
    assert ttl_seconds("5m") == 300
    assert ttl_seconds("12h") == 43_200
    assert ttl_seconds("1d") == 86_400
    assert ttl_seconds("forever") == math.inf
    # The entry lists 1h before 5m, and the split must still find 5m as the short one.
    assert ttl_keys(E) == ("5m", "1h")
    assert ttl_keys(entry(cache={"mode": "none"})) == (None, None)


def test_usage_splits_writes_into_short_and_one_hour_shares() -> None:
    usage = Usage(
        input_tokens=10_000, cache_write_tokens=8_000, cache_write_1h_tokens=3_000, output_tokens=0
    )
    assert split_writes(E, usage) == {"5m": 5_000, "1h": 3_000}
    # $0.006 uncached, 5,000 x $3/M x 1.25 = $0.01875 and 3,000 x $3/M x 2 = $0.018.
    assert usage_cost(E, usage).total_nusd == 42_750_000


def test_split_writes_edge_cases() -> None:
    none = Usage(input_tokens=10, output_tokens=1)
    assert split_writes(E, none) == {}
    one_ttl = entry(
        cache={"mode": "automatic", "read_multiplier": 0.1, "write_multipliers": {"30m": 1.25}}
    )
    usage = Usage(input_tokens=10, cache_write_tokens=8, cache_write_1h_tokens=3, output_tokens=1)
    assert split_writes(one_ttl, usage) == {"30m": 8}
    unpriced_writes = entry(cache={"mode": "automatic", "read_multiplier": 0.1})
    assert split_writes(unpriced_writes, usage) == {"": 8}
    only_long = Usage(
        input_tokens=10, cache_write_tokens=3, cache_write_1h_tokens=3, output_tokens=1
    )
    assert split_writes(E, only_long) == {"1h": 3}


def test_an_unpriced_model_costs_nothing_in_accounting() -> None:
    local = entry(model="fake/local", input_per_mtok=None, output_per_mtok=None, tiers=[])
    assert usage_cost(local, Usage(input_tokens=100, output_tokens=10)) == ZERO_COST


def test_decision_estimates_clamp_fractional_counts() -> None:
    usd = estimate_api_cost_usd(
        E, input_tokens=10_000, expected_cached=1e9, planned_writes={}, expected_output=-5.0
    )
    assert usd == pytest.approx(0.003)
    usd = estimate_api_cost_usd(
        E,
        input_tokens=10_000,
        expected_cached=0.4,
        planned_writes={"5m": 2_000},
        expected_output=99.6,
    )
    # 8,000 uncached + 2,000 written at 1.25x + 100 output tokens.
    assert usd == pytest.approx(0.024 + 0.0075 + 0.0015)


def test_gpu_time_is_prefill_plus_a_share_of_batched_decode() -> None:
    assert gpu_seconds(
        1_000, 500, Throughput(prefill_tps=5_000, decode_tps=1_000)
    ) == pytest.approx(0.7)
    with pytest.raises(ValueError):
        gpu_seconds(1, 1, Throughput(prefill_tps=0, decode_tps=1))


def test_congestion_price_grows_with_load_and_is_capped() -> None:
    assert congestion_price(0.0, kv_usage=0.9, running=9, waiting=9, max_num_seqs=10) == 0.0
    assert congestion_price(
        1.0, kv_usage=0.5, running=1, waiting=0, max_num_seqs=10
    ) == pytest.approx(1.0)
    assert congestion_price(
        1.0, kv_usage=0.1, running=7, waiting=1, max_num_seqs=10
    ) == pytest.approx(4.0)
    assert congestion_price(
        1.0, kv_usage=1.0, running=0, waiting=0, max_num_seqs=0
    ) == pytest.approx(99.0)


def test_local_decision_cost_by_how_the_gpu_is_paid_for() -> None:
    owned = PaymentConfig(mode="owned", active_watts=400, idle_watts=40, usd_per_kwh=0.36)
    # 10 s x 360 W = 3,600 J = 0.001 kWh, which is $0.00036, plus 10 s of congestion at $0.01.
    assert local_decision_cost(owned, gpu_s=10, congestion=0.01) == pytest.approx(0.00036 + 0.1)
    assert energy_joules(10, owned) == pytest.approx(3_600)
    rented = PaymentConfig(mode="rented_hourly", fixed_usd_per_hour=2.0)
    assert local_decision_cost(rented, gpu_s=10, congestion=0.01) == pytest.approx(0.1)
    serverless = PaymentConfig(mode="serverless", usd_per_second=0.001, cold_start_s=30)
    assert local_decision_cost(serverless, gpu_s=1, wall_s=2) == pytest.approx(0.002)
    assert local_decision_cost(serverless, gpu_s=1, wall_s=2, cold=True) == pytest.approx(0.032)


def test_local_rates_follow_how_the_gpu_is_paid_for() -> None:
    from switchyard.cost.estimate import local_rates

    owned = PaymentConfig(mode="owned", active_watts=350, idle_watts=50, usd_per_kwh=0.30)
    # 300 extra watts at 0.30 dollars a kWh is 300 / 3.6e6 x 0.30 dollars a second.
    gpu, wall = local_rates(owned, congestion=0.0)
    assert gpu == pytest.approx(300 / 3_600_000 * 0.30)
    assert wall == 0.0
    assert local_rates(owned, congestion=0.01)[0] == pytest.approx(gpu + 0.01)
    rented = PaymentConfig(mode="rented_hourly", fixed_usd_per_hour=1.2)
    assert local_rates(rented, congestion=0.02) == (0.02, 0.0)
    serverless = PaymentConfig(mode="serverless", usd_per_second=0.0005)
    assert local_rates(serverless, congestion=0.5) == (0.0, 0.0005)
