"""A routed request reaches the upstream exactly as the same request pinned to its model (M27).

Each case of `switchyard.bench.parity` runs once routed and once pinned, each
on a fresh gateway whose only allowed model sits behind a real adapter in
front of the fake server, and every request the adapters sent must match,
path, headers and body, apart from each request's own trace headers.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from switchyard.bench.parity import ADAPTERS, CASES, Case, compare_case, run_parity

# Cases that must reach the model, as against those both paths refuse before any call.
REFUSED = {"long_refused"}


@pytest.mark.parametrize("adapter", sorted(ADAPTERS))
@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
async def test_a_routed_request_reaches_the_upstream_as_its_pinned_twin(
    tmp_path: Path, adapter: str, case: Case
) -> None:
    row = await compare_case(tmp_path, adapter, case)
    assert row["difference"] is None, row["difference"]
    assert row["identical"] == row["requests"]
    assert (row["requests"] == 0) is (case.name in REFUSED)


async def test_a_long_request_with_no_output_limit_is_fitted_the_same_way_on_both_paths(
    tmp_path: Path,
) -> None:
    # Regression: a pinned request counted only the output limit its client set, so a prompt
    # that fit its window on its own went upstream whole with the app's default limit, which
    # the window could not hold, while the routed twin was fitted or refused.
    fitted = next(c for c in CASES if c.name == "long_fitted")
    for adapter in sorted(ADAPTERS):
        row = await compare_case(tmp_path / adapter, adapter, fitted)
        assert row["difference"] is None, row["difference"]
        assert row["requests"] > 0


async def test_the_parity_run_covers_breakpoints_keys_streams_and_tool_results(
    tmp_path: Path,
) -> None:
    summary = await run_parity(tmp_path / "results")
    metrics = summary["metrics"]
    assert summary["status"] == "measured"
    assert metrics["differing_cases"] == 0
    assert metrics["identical"] == metrics["requests"] > 0
    for feature in ("cache_breakpoints", "cache_keys", "streams", "tool_results"):
        assert metrics[feature] > 0, feature
    assert metrics["cases"] == len(CASES) * len(ADAPTERS)
