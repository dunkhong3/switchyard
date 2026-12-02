"""Drift detection (acceptance check of M15, design section 14.8)."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from support.gateway import GatewayHarness, gateway_harness
from switchyard.core.clock import utc_iso
from switchyard.execution.drift import MIN_ROWS, categorical_psi, cluster_psi, detect, ece, psi

OPEN = {
    "loop_guard": False,
    "cache": {"exact": False, "semantic": False},
    "limits": {"rpm": None, "tpm": None, "concurrent": None},
}


def test_psi_is_zero_for_the_same_mix_and_large_for_a_shifted_one() -> None:
    assert psi([10, 20, 30], [1, 2, 3]) == 0.0
    assert psi([50, 50], [90, 10]) > 0.2
    assert categorical_psi(["a"] * 50 + ["b"] * 50, ["a"] * 52 + ["b"] * 48) < 0.01
    assert categorical_psi(["a"] * 90 + ["b"] * 10, ["c"] * 100) > 0.2


def test_clusters_notice_embeddings_that_moved() -> None:
    rng = np.random.default_rng(0)
    before = rng.normal(0.0, 1.0, size=(400, 8))
    same = rng.normal(0.0, 1.0, size=(200, 8))
    moved = rng.normal(3.0, 1.0, size=(200, 8))
    steady = cluster_psi(before, same)
    shifted = cluster_psi(before, moved)
    assert steady is not None
    assert shifted is not None
    assert steady < 0.2 < shifted
    assert cluster_psi(before[:2], same) is None


def test_ece_is_zero_when_predictions_match_outcomes() -> None:
    assert ece([0.25] * 4, [0.0, 0.0, 0.0, 1.0]) == 0.0
    assert abs(ece([0.9] * 10, [0.0] * 10) - 0.9) < 1e-9


async def send(h: GatewayHarness, task: str, n: int) -> list[str]:
    ids = []
    for i in range(n):
        body = {
            "model": "switchyard/auto",
            "messages": [{"role": "user", "content": f"{task} item {i}."}],
            "max_tokens": 10,
            "switchyard": {"task": task},
        }
        sent = await h.client.post("/v1/chat/completions", json=body)
        assert sent.status_code == 200, sent.text
        ids.append(sent.headers["x-switchyard-request-id"])
    await h.gateway.ledger.flush()
    return ids


def move(h: GatewayHarness, ids: list[str], days: float) -> None:
    path = str(h.gateway.config.storage.db_url).split("///", 1)[1]
    when = utc_iso(datetime.now(UTC) - timedelta(days=days))
    conn = sqlite3.connect(path)
    with conn:
        conn.executemany(
            "UPDATE requests SET received_at = ? WHERE id = ?", [(when, i) for i in ids]
        )
    conn.close()


async def test_a_shifted_task_mix_raises_a_drift_alert(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, overrides={"apps": {"default": OPEN}}) as h:
        earlier = await send(h, "extract", MIN_ROWS) + await send(h, "classify", 10)
        move(h, earlier, 20)
        await send(h, "reason", MIN_ROWS)
        found = await detect(h.gateway, datetime.now(UTC))
    assert found["psi"]["task_mix"] > 0.2
    assert any("task mix" in alert for alert in found["alerts"])


async def test_a_steady_mix_raises_nothing_and_a_thin_week_is_skipped(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, overrides={"apps": {"default": OPEN}}) as h:
        earlier = await send(h, "extract", MIN_ROWS)
        move(h, earlier, 20)
        thin = await detect(h.gateway, datetime.now(UTC))
        await send(h, "extract", MIN_ROWS)
        steady = await detect(h.gateway, datetime.now(UTC))
    assert thin["alerts"] == []
    assert "skipped" in thin
    assert steady["alerts"] == []
    assert steady["psi"]["task_mix"] < 0.01
