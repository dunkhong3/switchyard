"""Counting the stored requests in which the personal-data detector finds anything (M21)."""

from __future__ import annotations

from pathlib import Path

from support.gateway import gateway_harness
from switchyard.cli.ledger_cmds import _pii_scan


async def test_the_scan_counts_flagged_requests_and_keeps_no_content(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        for text in ("Name a prime.", "Write to jane.doe@example.com about the invoice."):
            body = {"model": "fake/small", "messages": [{"role": "user", "content": text}]}
            assert (await h.client.post("/v1/chat/completions", json=body)).status_code == 200
        await h.gateway.ledger.flush()
        db_url = h.gateway.config.storage.db_url
    summary = await _pii_scan(db_url, "default")
    assert summary == {"app": "default", "requests": 2, "flagged": 1, "kinds": {"email": 1}}
