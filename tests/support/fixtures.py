"""Loading the hand-written provider fixtures (design section 20.6)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "providers"


def fixture(provider: str, name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / provider / f"{name}.json").read_text())


def response_for(data: dict[str, Any]) -> httpx.Response:
    if "sse" in data:
        return httpx.Response(
            200, content=data["sse"].encode(), headers={"content-type": "text/event-stream"}
        )
    spec = data["response"]
    return httpx.Response(spec["status"], json=spec["body"], headers=spec.get("headers", {}))
