"""The specialist of M17 as a dry run on the fake server, from split to comparison (M29)."""

from __future__ import annotations

import json
from pathlib import Path

from switchyard.bench.specialist import SpecialistSettings, run_specialist


async def test_a_dry_run_samples_trains_a_stand_in_and_compares_it_with_its_base(
    tmp_path: Path,
) -> None:
    summary = await run_specialist(SpecialistSettings.dry(root=tmp_path, items=30))
    assert summary["status"] == "dry_run"
    m = summary["metrics"]
    assert m["base"] == "fake/small"
    assert m["adapter"] == "fake/small+extract"
    assert m["items"]["train"] + m["items"]["heldout"] == 30
    assert m["sampled"] == m["items"]["train"] * 2
    assert 0 < m["verified"] <= m["sampled"]
    assert m["training"]["dry_run"] is True
    shares = {s["model"]: s for s in m["shares"]}
    assert set(shares) == {"fake/small", "fake/small+extract"}
    assert all(s["n"] == m["items"]["heldout"] for s in shares.values())
    (difference,) = m["differences"]
    assert difference["variant"] == "fake/small+extract"
    assert 0.0 <= difference["mcnemar_p"] <= 1.0
    assert m["registered"] == {"done": False, "why": "a dry run registers nothing"}
    folder = tmp_path / "m17" / summary["run_id"]
    pairs = (folder / "train" / "pairs.jsonl").read_text().splitlines()
    assert len(pairs) == m["verified"]
    assert set(json.loads(pairs[0])) == {"id", "messages", "completion"}
    assert json.loads((folder / "train" / "adapter" / "adapter_config.json").read_text())[
        "stand_in"
    ]
    assert (folder / "catalog_entry.yaml").exists()
    assert (folder / "report.md").exists()
