"""Break-even utilization and volume against hand calculations (experiment E9)."""

from __future__ import annotations

import pytest

from switchyard.bench.breakeven import Hosted, analyse, break_even, local_per_request


def test_break_even_matches_the_hand_calculation() -> None:
    # 1.20 dollars an hour over 2 requests a second against 0.0005 dollars a
    # request is 1.2 / (0.0005 x 2 x 3600) = 1/3, and the month's volume at
    # that utilization is 1/3 x 2 x 3600 x 730 = 1,752,000 requests.
    hosted = Hosted(input_per_mtok=0.25, output_per_mtok=2.5)
    assert hosted.per_request(1_000, 100) == pytest.approx(0.0005)
    result = analyse(
        fixed_usd_per_hour=1.2, max_rate=2.0, input_tokens=1_000, output_tokens=100, hosted=hosted
    )
    assert result["break_even_utilization"] == pytest.approx(1 / 3)
    assert result["monthly_requests"] == pytest.approx(1_752_000)
    assert local_per_request(1.2, 2.0, 1 / 3, 0.0) == pytest.approx(0.0005)
    assert len(result["curve"]) == 20
    assert len(result["sensitivity"]) == 9


def test_cached_prompts_cost_less_on_the_hosted_side() -> None:
    # Half of 1,000 prompt tokens cached at a tenth of the price leaves 550
    # paid tokens at 0.5 dollars per million, plus 100 output tokens at 2.
    hosted = Hosted(input_per_mtok=0.5, output_per_mtok=2.0)
    assert hosted.per_request(1_000, 100, hit_rate=0.5) == pytest.approx(0.000475)


def test_self_hosting_never_pays_when_energy_costs_more_than_the_api() -> None:
    assert break_even(1.0, 2.0, hosted_usd=0.0001, energy_usd=0.0002) is None
    assert break_even(1.0, 0.0, hosted_usd=0.01) is None
    hosted = Hosted(input_per_mtok=0.01, output_per_mtok=0.01)
    result = analyse(
        fixed_usd_per_hour=100.0, max_rate=0.01, input_tokens=10, output_tokens=10, hosted=hosted
    )
    assert result["break_even_utilization"] > 1
    assert result["monthly_requests"] is None
