from __future__ import annotations

from decimal import Decimal

from switchyard.cost.money import apportion, format_usd, nusd_to_usd, usd_to_nusd


def test_rounding_is_half_away_from_zero_once() -> None:
    assert usd_to_nusd(Decimal("0.0000000005")) == 1
    assert usd_to_nusd(Decimal("0.0000000004999")) == 0
    assert usd_to_nusd(Decimal("-0.0000000005")) == -1
    assert usd_to_nusd(Decimal("1.5")) == 1_500_000_000


def test_conversion_back_to_dollars_is_exact() -> None:
    assert nusd_to_usd(1_500_000_000) == Decimal("1.5")
    assert nusd_to_usd(1) == Decimal("0.000000001")


def test_dollar_strings_have_nine_exact_decimals() -> None:
    assert format_usd(0) == "0.000000000"
    assert format_usd(1_234_567_890) == "1.234567890"
    assert format_usd(-5) == "-0.000000005"
    assert format_usd(12_000_000_000) == "12.000000000"


def test_apportion_hands_leftovers_to_the_largest_fractions_then_by_key() -> None:
    assert apportion(10, {"a": 1, "b": 1, "c": 1}) == {"a": 4, "b": 3, "c": 3}
    assert apportion(7, {"a": 0.5, "b": 0, "c": 1.5}) == {"a": 2, "b": 0, "c": 5}
    assert apportion(1_000_000_007, {"x": 1 / 3, "y": 2 / 3}) == {
        "x": 333_333_336,
        "y": 666_666_671,
    }


def test_apportion_of_nothing_or_over_no_weight_is_all_zero() -> None:
    assert apportion(0, {"a": 1.0}) == {"a": 0}
    assert apportion(5, {"a": 0.0, "b": -1.0}) == {"a": 0, "b": 0}
    assert apportion(5, {}) == {}
