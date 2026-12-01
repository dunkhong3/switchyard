from __future__ import annotations

from pathlib import Path

import pytest

from support.catalog import entry
from switchyard.core.errors import SpendRefused
from switchyard.evals.spend import SpendGuard, budget_nusd, worst_case_nusd

FLAGS = {"SWITCHYARD_ALLOW_PAID": "1", "SWITCHYARD_DEV_BUDGET_USD": "1.00"}


def test_paid_calls_need_both_flags(tmp_path: Path) -> None:
    for env in (
        {},
        {"SWITCHYARD_ALLOW_PAID": "1"},
        {"SWITCHYARD_DEV_BUDGET_USD": "5"},
        {**FLAGS, "SWITCHYARD_ALLOW_PAID": "yes"},
    ):
        guard = SpendGuard(env, path=tmp_path / "spend.json")
        with pytest.raises(SpendRefused):
            guard.reserve(1)
        assert guard.refusals == 1


def test_reservations_stop_at_the_smaller_of_run_cap_and_budget(tmp_path: Path) -> None:
    guard = SpendGuard(FLAGS, run_cap_nusd=300_000_000, path=tmp_path / "spend.json")
    first = guard.reserve(200_000_000)
    with pytest.raises(SpendRefused, match="does not fit"):
        guard.reserve(200_000_000)
    guard.settle(first, 50_000_000)
    second = guard.reserve(200_000_000)
    guard.release(second)
    assert guard.run_spent_nusd == 50_000_000
    assert guard.outstanding_nusd == 0
    assert guard.headroom_nusd() == 250_000_000


def test_spend_persists_across_guards_and_runs(tmp_path: Path) -> None:
    path = tmp_path / "spend.json"
    one = SpendGuard(FLAGS, path=path, run_id="a")
    one.settle(one.reserve(600_000_000), 600_000_000)
    two = SpendGuard(FLAGS, path=path, run_id="b")
    assert two.spent_nusd() == 600_000_000
    with pytest.raises(SpendRefused):
        two.reserve(500_000_000)
    two.settle(two.reserve(400_000_000), 100_000_000)
    assert SpendGuard(FLAGS, path=path).spent_nusd() == 700_000_000
    one.settle(one.reserve(1), 0)


def test_worst_case_writes_every_input_token_at_the_dearest_rate() -> None:
    e = entry()
    # 1,000 input tokens at $3/M x 2 for one-hour writes, plus 100 output at $15/M.
    assert worst_case_nusd(e, input_tokens=1_000, max_output_tokens=100) == 6_000_000 + 1_500_000
    local = entry(model="fake/local", input_per_mtok=None, output_per_mtok=None, tiers=[])
    assert worst_case_nusd(local, input_tokens=10**6, max_output_tokens=10**6) == 0
    assert budget_nusd({"SWITCHYARD_DEV_BUDGET_USD": "nope"}) == 0
