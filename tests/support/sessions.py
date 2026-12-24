"""An agent's client, which grows one conversation through the gateway step by step."""

from __future__ import annotations

import json
from typing import Any

import httpx

LOOKUP = {
    "type": "function",
    "function": {
        "name": "lookup",
        "parameters": {
            "type": "object",
            "properties": {"order": {"type": "integer"}},
            "required": ["order"],
        },
    },
}
# A tool's result that shows no trouble.
FINE = '{"status": "delivered"}'


class Session:
    """A client that grows one conversation with a tool call and its result at each step."""

    def __init__(self, client: httpx.AsyncClient, name: str, lease: str | None = None) -> None:
        self.client = client
        self.controls: dict[str, Any] = {"session_id": name}
        if lease is not None:
            self.controls["lease_id"] = lease
        self.messages: list[dict[str, Any]] = [{"role": "user", "content": "Refund order 3001."}]
        self.steps = 0

    async def send(self, n: int = 1, **controls: Any) -> httpx.Response:
        body = {
            "model": "switchyard/auto",
            "messages": self.messages,
            "tools": [LOOKUP],
            "temperature": 0,
            "max_tokens": 64,
            "n": n,
            "switchyard": {**self.controls, **controls},
        }
        resp = await self.client.post("/v1/chat/completions", json=body)
        assert resp.status_code == 200, resp.text
        return resp

    def tool_step(self, result: str) -> None:
        self.steps += 1
        call = {
            "id": f"c{self.steps}",
            "type": "function",
            "function": {"name": "lookup", "arguments": json.dumps({"order": 3000 + self.steps})},
        }
        self.messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
        self.messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
