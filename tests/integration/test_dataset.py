"""Capture mode and `switchyard dataset build` (M16, design section 14.1)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from support.gateway import GatewayHarness, gateway_harness
from switchyard.cli.dataset_cmds import since_moment
from switchyard.evals.dataset import build_dataset
from switchyard.evals.suites import Item, build, load_suites

TRADING = {
    "capture": True,
    "store_content": "none",
    "loop_guard": False,
    "cache": {"exact": False, "semantic": False},
    "limits": {"rpm": None, "tpm": None, "concurrent": None},
}


async def ask(h: GatewayHarness, text: str, **controls: object) -> None:
    body = {
        "model": "fake/large" if not controls else "fake/small",
        "messages": [{"role": "user", "content": text}],
        "switchyard": controls,
    }
    sent = await h.client.post(
        "/v1/chat/completions", json=body, headers={"x-switchyard-app": "trading"}
    )
    assert sent.status_code == 200, sent.text


async def test_a_capturing_app_becomes_a_suite_without_duplicates_or_private_items(
    tmp_path: Path,
) -> None:
    async with gateway_harness(tmp_path, overrides={"apps": {"trading": TRADING}}) as h:
        await ask(h, "Summarize the quarterly report for the desk.")
        await ask(h, "Extract the ticker and the price from this note: ACME at 41.20.")
        await ask(h, "Classify this headline as positive or negative: shares jump.")
        await ask(h, "Summarize the quarterly report for the desk.")  # exact duplicate
        await ask(h, "summarize the quarterly report for the desk")  # near duplicate
        await ask(h, "Draft a reply to my private note.", sensitivity="private")
        await h.gateway.ledger.flush()
        config = h.gateway.config
    out = tmp_path / "personal"
    summary = build_dataset(config, "trading", datetime.now(UTC) - timedelta(days=1), out)
    assert summary["items"] == 3
    assert summary["dropped"] == {"duplicate": 1, "near_duplicate": 1, "private": 1}
    suites = load_suites(tmp_path / "none", personal=out)
    suite = suites["personal_trading"]
    assert suite.scorer["reference"] == "gold"
    items = build(suite)
    assert isinstance(items, list)
    assert len(items) == 3
    first: Item = items[0]
    assert first.gold
    assert first.messages[-1]["role"] == "user"


async def test_an_app_without_capture_stores_nothing_to_build_from(tmp_path: Path) -> None:
    quiet = {**TRADING, "capture": False}
    async with gateway_harness(tmp_path, overrides={"apps": {"trading": quiet}}) as h:
        await ask(h, "Summarize the quarterly report for the desk.")
        await h.gateway.ledger.flush()
        config = h.gateway.config
    summary = build_dataset(config, "trading", datetime.now(UTC) - timedelta(days=1), tmp_path)
    assert summary["items"] == 0


def test_since_reads_days_hours_and_dates() -> None:
    now = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
    assert since_moment("14d", now) == now - timedelta(days=14)
    assert since_moment("6h", now) == now - timedelta(hours=6)
    assert since_moment("2026-11-01", now) == datetime(2026, 11, 1, tzinfo=UTC)
