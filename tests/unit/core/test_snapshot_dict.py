"""A snapshot written out, which decisions keep in their traces and hash (design section 7.1)."""

from __future__ import annotations

from dataclasses import asdict

from switchyard.core.snapshot import BackendState, Snapshot


def test_a_snapshot_written_out_is_what_it_holds_and_shares_nothing_with_it() -> None:
    snap = Snapshot(
        taken_at="2026-12-26T00:00:00Z",
        lambda_=30.0,
        backends={"api|m": BackendState(rate_wait_s=0.5, ttft_ms=700.0, output_tps=120.0)},
        token_ratios={"m": 1.1},
        budgets_exhausted=("day",),
        budget_remaining_usd={"month": 3.0},
        session_model="m",
    )
    written = snap.as_dict()
    whole = asdict(snap)
    whole["lambda"] = whole.pop("lambda_")
    assert written == whole
    assert Snapshot.from_dict(written) == snap
    before = snap.digest()
    for part in ("backends", "token_ratios", "budget_remaining_usd"):
        written[part].clear()
    assert snap.digest() == before
    assert snap.backends["api|m"].as_dict() == asdict(snap.backends["api|m"])
