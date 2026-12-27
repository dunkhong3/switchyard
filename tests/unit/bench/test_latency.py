"""How far off our estimate of a hosted call's time is, read from ledgers (M37)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sqlalchemy import create_engine, insert

from switchyard.bench.latency import ENOUGH, read_calls, run_latency
from switchyard.bench.publish import latency_block, report_markdown
from switchyard.cost.catalog import load_catalog
from switchyard.telemetry.ledger.schema import attempts, metadata, requests

CATALOG = load_catalog("catalog/models.yaml")
QUICK, SLOW = "openai/gpt-6-luna", "openai/gpt-6.1-terra"


def _ledger(path: Path, calls: list[dict[str, Any]]) -> Path:
    """A ledger that holds these calls, which are finished ones unless they say otherwise."""
    engine = create_engine(f"sqlite:///{path}")
    metadata.create_all(engine)
    asked, tried = [], []
    for call in calls:
        asked.append(
            {
                "id": call["id"],
                "received_at": "2026-12-26T00:00:00Z",
                "app": "eval",
                "key_id": "none",
                "inbound": "openai",
                "requested_model": call["model"],
                "stream": 0,
                "task": "tool_step",
                "sensitivity": "internal",
                "config_hash": "x",
                "cache_result": "miss",
                "status": "ok",
                "http_status": 200,
                "usage_estimated": call.get("estimated", 0),
            }
        )
        tried.append(
            {
                "request_id": call["id"],
                "n": 1,
                "backend_id": call.get("provider", "openai"),
                "model": call["model"],
                "started_at": "2026-12-26T00:00:00Z",
                "total_ms": call["took"],
                "status": call.get("status", "ok"),
                "input_tokens": 500,
                "output_tokens": call["wrote"],
            }
        )
    with engine.begin() as conn:
        conn.execute(insert(requests), asked)
        conn.execute(insert(attempts), tried)
    engine.dispose()
    return path


def _calls(model: str, start: float, tps: float, n: int, first: int = 0) -> list[dict[str, Any]]:
    rng = np.random.default_rng(len(model))
    wrote = rng.integers(20, 600, n)
    took = (start + 1000.0 / tps * wrote) * rng.lognormal(0.0, 0.1, n)
    return [
        {"id": f"{first + i:06d}", "model": model, "wrote": int(w), "took": round(float(t))}
        for i, (w, t) in enumerate(zip(wrote, took, strict=True))
    ]


def test_the_estimates_are_tested_on_calls_that_they_have_not_seen(tmp_path: Path) -> None:
    # The quick model gets a third as fast halfway through, which its prior cannot know of.
    quick = _calls(QUICK, 400, 250, ENOUGH) + _calls(QUICK, 1200, 83, ENOUGH, first=ENOUGH)
    slow = _calls(SLOW, 2000, 40, ENOUGH, first=2 * ENOUGH)
    ledger = _ledger(tmp_path / "one.db", quick + slow)
    # A second ledger that began as a copy of the first adds only the calls that are its own.
    copy = _ledger(tmp_path / "two.db", [*slow, *_calls(SLOW, 2000, 40, 30, first=9000)])
    summary = run_latency([ledger, copy], CATALOG, root=tmp_path / "results")
    m = summary["metrics"]
    assert (m["calls"], m["tested"]) == (3 * ENOUGH + 30, ENOUGH + ENOUGH // 2 + 15)
    by_model = {row["model"]: row for row in m["models"]}
    steady = by_model[SLOW]
    assert steady["prior"]["off"] < 0.15
    assert steady["ledger"]["off"] < 0.15
    assert steady["guess"]["off"] > 0.3
    assert steady["latency_prior"]["ttft_ms_p50"] == pytest.approx(2000, rel=0.15)
    assert steady["latency_prior"]["output_tps_p50"] == pytest.approx(40, rel=0.15)
    changed = by_model[QUICK]
    assert changed["prior"]["off"] > 0.5
    assert changed["ledger"]["off"] < 0.15
    # Knowing the speed does not say how much the model will write.
    assert changed["ledger_expected"]["off"] > changed["ledger"]["off"]
    said = "\n".join(latency_block(summary))
    assert f"{m['calls']} of them" in said
    assert "GPT-6 Luna" in said
    assert "GPT-6.1 Terra" in report_markdown(summary)


def test_only_finished_calls_of_a_hosted_model_count_and_they_come_in_order(
    tmp_path: Path,
) -> None:
    good = _calls(QUICK, 400, 250, 3)
    left_out = [
        {"id": "000100", "model": QUICK, "wrote": 50, "took": 900, "status": "error"},
        {"id": "000101", "model": QUICK, "wrote": 50, "took": 900, "estimated": 1},
        {"id": "000102", "model": QUICK, "wrote": 0, "took": 900},
        {"id": "000103", "model": "fake/large", "wrote": 50, "took": 900, "provider": "fake"},
        {"id": "000104", "model": "local/gpt-oss-20b", "wrote": 50, "took": 900, "provider": "gpu"},
        {"id": "000105", "model": "no/such-model", "wrote": 50, "took": 900},
    ]
    ledger = _ledger(tmp_path / "one.db", [*reversed(good), *left_out])
    found = read_calls([ledger], CATALOG)
    assert list(found) == [("openai", QUICK)]
    assert [c.request_id for c in found["openai", QUICK]] == ["000000", "000001", "000002"]


def test_too_few_calls_or_a_missing_ledger_are_refused(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path / "one.db", _calls(QUICK, 400, 250, ENOUGH - 1))
    with pytest.raises(ValueError, match="no hosted model has 200 finished calls"):
        run_latency([ledger], CATALOG, root=tmp_path / "results")
    with pytest.raises(ValueError, match="no ledger at"):
        run_latency([ledger, tmp_path / "none.db"], CATALOG, root=tmp_path / "results")
    assert not (tmp_path / "results").exists()
    assert not (tmp_path / "none.db").exists()
