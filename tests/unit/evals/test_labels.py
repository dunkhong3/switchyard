"""The statistics that say whether the judge agrees with a person (design section 14.5)."""

from __future__ import annotations

import pytest

from switchyard.evals.labels import Item, compare, kappa, pick


def test_kappa_is_agreement_corrected_for_chance() -> None:
    assert kappa([("accept", "accept"), ("reject", "reject")]) == 1.0
    # 20 agree on accept, 15 on reject, and 15 disagree, which chance alone would half explain.
    pairs = (
        [("accept", "accept")] * 20
        + [("accept", "reject")] * 5
        + [("reject", "accept")] * 10
        + [("reject", "reject")] * 15
    )
    assert kappa(pairs) == pytest.approx(0.4)
    assert kappa([("accept", "accept")] * 3) is None
    assert kappa([]) is None


def test_compare_counts_the_answers_both_labelled() -> None:
    person = {"r1": "accept", "r2": "reject", "r3": "partial", "r4": "accept"}
    judge = {"r1": "accept", "r2": "accept", "r3": "partial", "r9": "reject"}
    result = compare(person, judge)
    assert result["answers"] == 3
    assert result["agreement"] == pytest.approx(2 / 3)
    assert result["confusion"]["reject"]["accept"] == 1
    assert result["confusion"]["accept"]["accept"] == 1
    assert not result["calibrated"]
    many = {f"r{i}": "accept" if i % 2 else "reject" for i in range(40)}
    assert compare(many, many)["calibrated"]
    assert compare(person, {})["answers"] == 0


def test_the_seed_fixes_the_order_so_a_session_can_go_on() -> None:
    items = [Item(f"r{i}", "q", "a") for i in range(10)]
    first = pick(items, 4, seed=3)
    assert first == pick(items, 4, seed=3)
    assert first != pick(items, 4, seed=4)
    assert len(pick(items, 40, seed=3)) == 10
