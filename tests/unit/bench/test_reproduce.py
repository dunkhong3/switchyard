"""`switchyard report reproduce` (M18)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from switchyard.bench.reproduce import command, compare, fake_config, reproduce

ROOT = Path(__file__).resolve().parents[3]


def test_a_temporary_config_and_a_missing_local_result_are_replaced(tmp_path: Path) -> None:
    manifest = {
        "argv": [
            ".venv/bin/switchyard",
            "bench",
            "breakeven",
            "results/e2/old/summary.json",
            "--config",
            "<tmp>",
        ]
    }
    argv = command(manifest, tmp_path / "config.yaml", docs=Path("docs/results"))
    assert argv == [
        "bench",
        "breakeven",
        "docs/results/e2/summary.json",
        "--config",
        str(tmp_path / "config.yaml"),
    ]


def test_the_fake_config_keeps_everything_on_fast_fakes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(ROOT)
    raw = yaml.safe_load(fake_config(tmp_path).read_text())
    fakes = [p for p in raw["providers"] if p["kind"] == "fake"]
    assert fakes
    assert all(p["profile_file"].endswith("fast.yaml") for p in fakes)
    assert raw["router"]["embedder"]["model"] == "hash"
    assert str(tmp_path) in raw["storage"]["db_url"]
    assert raw["evals"]["judge_audit_rate"] == 0.0


def test_a_simulation_must_match_exactly_and_a_latency_within_a_factor_of_two() -> None:
    sim = {"status": "simulated", "metrics": {"rows": [1, 2]}}
    assert compare("e8", sim, {**sim})[0]
    assert not compare("e8", sim, {"status": "simulated", "metrics": {"rows": [1, 3]}})[0]

    def e1(pinned: float, routed: float) -> dict[str, object]:
        return {
            "status": "measured",
            "metrics": {
                "points": [
                    {"config": "pinned", "concurrency": 1, "added_p50_ms": {"median": pinned}},
                    {"config": "routed", "concurrency": 1, "added_p50_ms": {"median": routed}},
                ]
            },
        }

    assert compare("e1", e1(0.6, 0.75), e1(1.0, 1.2))[0]
    assert not compare("e1", e1(0.6, 0.75), e1(2.0, 1.2))[0]
    dry = {"status": "dry_run", "metrics": {}}
    assert compare("e2", dry, dry) == (True, "the dry run still passes")


def test_a_parity_run_must_count_the_same_requests_the_same_way() -> None:
    def parity(identical: int, requests: int) -> dict[str, object]:
        return {"status": "measured", "metrics": {"identical": identical, "requests": requests}}

    agrees, detail = compare("parity", parity(88, 88), parity(88, 88))
    assert agrees
    assert detail == "88 of 88 requests the same routed and pinned"
    assert compare("parity", parity(88, 88), parity(86, 88)) == (False, "the counts changed")


def test_paid_runs_are_skipped_without_running_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(ROOT)
    docs = tmp_path / "docs"
    (docs / "bootstrap").mkdir(parents=True)
    (docs / "bootstrap" / "manifest.json").write_text(json.dumps({"argv": ["x", "router"]}))
    (docs / "bootstrap" / "summary.json").write_text(json.dumps({"status": "measured"}))
    [found] = reproduce(docs=docs, work=tmp_path / "work")
    assert (found.experiment, found.status, found.agrees) == ("bootstrap", "skipped", None)
    assert (tmp_path / "work" / "outcomes.json").exists()


def test_runs_that_replay_captured_traffic_or_spend_money_are_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: E6 and E7 replays of long-horizon-agents' sessions spent money on real
    # models and read this machine's ledger, but nothing marked them, so reproduce re-ran them.
    monkeypatch.chdir(ROOT)
    docs = tmp_path / "docs"
    for experiment, settings in (("e6", {"paid": "true"}), ("e7", {"captured": "lha"})):
        (docs / experiment).mkdir(parents=True)
        manifest = {"argv": ["x", "bench"], "settings": settings}
        (docs / experiment / "manifest.json").write_text(json.dumps(manifest))
        (docs / experiment / "summary.json").write_text(json.dumps({"status": "measured"}))
    found = {o.experiment: o for o in reproduce(docs=docs, work=tmp_path / "work")}
    assert found["e6"].detail == "it spends money"
    assert found["e7"].detail == "it replays the traffic that this machine captured"
    assert {o.status for o in found.values()} == {"skipped"}


def test_a_run_kept_under_a_name_of_its_own_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A run of E1 from before a change sits beside E1's current run, and running its command
    # again would measure the current code, so reproducing it cannot reproduce it.
    monkeypatch.chdir(ROOT)
    docs = tmp_path / "docs"
    (docs / "e1-before").mkdir(parents=True)
    manifest = {"experiment": "e1", "argv": ["x", "bench", "gateway"], "settings": {}}
    (docs / "e1-before" / "manifest.json").write_text(json.dumps(manifest))
    (docs / "e1-before" / "summary.json").write_text(json.dumps({"status": "measured"}))
    [found] = reproduce(docs=docs, work=tmp_path / "work")
    assert (found.experiment, found.status, found.agrees) == ("e1-before", "skipped", None)
    assert "keeps a run of e1" in found.detail
