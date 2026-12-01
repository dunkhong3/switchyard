"""The paired comparison of experiment E3 on cells made by hand."""

from __future__ import annotations

from typing import Any

import pytest

from switchyard.bench.quantization import compare, per_dollar


def cells() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i in range(10):
        out.append(
            {
                "suite": "s",
                "item_id": f"i{i}",
                "repeat": 0,
                "model": "ref",
                "acceptable": True,
                "total_ms": 1000,
            }
        )
        out.append(
            {
                "suite": "s",
                "item_id": f"i{i}",
                "repeat": 0,
                "model": "q4",
                "acceptable": i >= 3,
                "total_ms": 500,
            }
        )
    out.append({"suite": "s", "item_id": "skipped", "repeat": 0, "model": "q4", "acceptable": None})
    return out


def test_a_variant_is_compared_with_the_reference_on_the_same_items() -> None:
    result = compare(cells(), "ref", ("q4", "missing"))
    [diff] = result["differences"]
    assert diff["variant"] == "q4"
    assert diff["items"] == 10
    assert diff["difference"] == pytest.approx(-0.3)
    low, high = diff["interval"]
    assert low < -0.3 < high <= 0.0
    # Three discordant pairs, all one way, give an exact two-sided p of 2 x 0.5^3.
    assert diff["mcnemar_p"] == pytest.approx(0.25)
    shares = {r["model"]: r for r in result["shares"]}
    assert shares["q4"]["acceptable"] == pytest.approx(0.7)
    assert shares["ref"]["seconds_per_item"] == pytest.approx(1.0)


def test_quality_per_gpu_second_and_per_dollar() -> None:
    shares = compare(cells(), "ref", ("q4",))["shares"]
    rows = {r["model"]: r for r in per_dollar(shares, {"q4": 3.6})}
    assert rows["q4"]["acceptable_per_gpu_second"] == pytest.approx(1.4)
    # Half a second at 3.6 dollars an hour costs half a millidollar.
    assert rows["q4"]["acceptable_per_usd"] == pytest.approx(0.7 / 0.0005)
    assert rows["ref"]["acceptable_per_usd"] is None
