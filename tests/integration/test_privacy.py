"""Personal data raises a request to private, so it never leaves the machine (design section 16.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import select

from support.gateway import gateway_harness
from switchyard.telemetry.ledger.schema import requests

PERSONAL = [{"role": "user", "content": "Draft a reply to bob@example.test about his invoice."}]
PLAIN = [{"role": "user", "content": "Draft a reply about the invoice."}]


async def test_a_request_with_personal_data_stays_on_the_machine(tmp_path: Path) -> None:
    apps = {"open": {"pii_action": "off"}}
    async with gateway_harness(tmp_path, overrides={"apps": apps}) as h:

        async def ask(model: str, messages: list[dict[str, Any]], app: str = "default") -> Any:
            body = {"model": model, "messages": messages}
            headers = {"x-switchyard-app": app}
            return await h.client.post("/v1/chat/completions", json=body, headers=headers)

        refused = await ask("fake/large", PERSONAL)
        assert refused.status_code == 403, refused.text
        assert "private" in refused.json()["error"]["message"]
        routed = await ask("switchyard/auto", PERSONAL)
        assert routed.status_code == 200
        assert routed.headers["x-switchyard-provider"] == "fake-local"
        # Without personal data, with the check off, or from the eval app, the API model serves.
        assert (await ask("fake/large", PLAIN)).status_code == 200
        assert (await ask("fake/large", PERSONAL, app="open")).status_code == 200
        assert (await ask("fake/large", PERSONAL, app="eval")).status_code == 200
        assert h.gateway.metrics.pii_upgrades_total.labels("default")._value.get() == 2
        await h.gateway.ledger.flush()
        async with h.gateway.db.connect() as conn:
            rows = (await conn.execute(select(requests.c.app, requests.c.sensitivity))).all()
    assert sorted(rows) == sorted(
        [
            ("default", "private"),
            ("default", "private"),
            ("default", "internal"),
            ("open", "internal"),
            ("eval", "internal"),
        ]
    )
