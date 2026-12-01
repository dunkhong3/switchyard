"""A request through the gateway to llama.cpp on the 'cpu-dev' profile (an acceptance check of M10).

It needs `llama-server` on the PATH and the profile's GGUF file in
`var/models/`, which `switchyard fleet fetch cpu-dev` downloads, and it
skips with the reason otherwise.
"""

from __future__ import annotations

import json
import shutil
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from support.gateway import gateway_harness
from switchyard.local import launcher
from switchyard.local.scraper import Scraper

pytestmark = pytest.mark.llamacpp

REPO = Path(__file__).resolve().parents[2]
PROFILE = REPO / "deploy" / "llamacpp" / "cpu-dev.yaml"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def llama(tmp_path_factory: pytest.TempPathFactory) -> Iterator[launcher.Command]:
    if shutil.which("llama-server") is None:
        pytest.skip("llama.cpp is not installed (H4), so `llama-server` is not on the PATH")
    server = dict(launcher.load_profile(PROFILE).servers["small"])
    models = REPO / "var" / "models"
    if not (models / str(server["gguf"])).exists():
        pytest.skip(f"{server['gguf']} is missing, so run `switchyard fleet fetch cpu-dev`")
    server["port"] = free_port()
    command = launcher.render_llamacpp(server, models_dir=models)
    folder = tmp_path_factory.mktemp("llama")
    launcher.up("e2e-cpu-dev", command, timeout_s=300, logs=folder, fleet_file=folder / "f.json")
    yield command
    launcher.down("e2e-cpu-dev", grace_s=10, fleet_file=folder / "f.json")


def overrides(command: launcher.Command) -> dict[str, Any]:
    return {
        "providers": [
            {
                "id": "llamacpp-cpu",
                "kind": "openai_compat",
                "profile": "llamacpp",
                "base_url": f"{command.base_url}/v1",
                "local": True,
            }
        ],
        "models": [
            {
                "id": "local/gemma-4-e4b",
                "provider": "llamacpp-cpu",
                "upstream": "gemma-4-e4b",
                "overrides": {"context_window": 16384},
            }
        ],
        "reliability": {"timeouts": {"local": {"ttft_s": 240, "attempt_s": 300}}},
    }


async def test_a_request_with_a_tool_and_a_schema_succeeds_end_to_end(
    llama: launcher.Command, tmp_path: Path
) -> None:
    async with gateway_harness(tmp_path, overrides=overrides(llama)) as h:
        weather = {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
        tool_call = await h.client.post(
            "/v1/chat/completions",
            json={
                "model": "local/gemma-4-e4b",
                "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
                "tools": [weather],
                "tool_choice": "required",
                "max_tokens": 200,
            },
            timeout=300,
        )
        assert tool_call.status_code == 200, tool_call.text
        assert tool_call.headers["x-switchyard-provider"] == "llamacpp-cpu"
        call = tool_call.json()["choices"][0]["message"]["tool_calls"][0]
        assert call["function"]["name"] == "get_weather"
        assert "Paris" in call["function"]["arguments"]
        schema = {
            "type": "object",
            "properties": {"capital": {"type": "string"}},
            "required": ["capital"],
            "additionalProperties": False,
        }
        answer = await h.client.post(
            "/v1/chat/completions",
            json={
                "model": "local/gemma-4-e4b",
                "messages": [{"role": "user", "content": "What is the capital of France?"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "answer", "schema": schema},
                },
                "max_tokens": 60,
            },
            timeout=300,
        )
        assert answer.status_code == 200, answer.text
        assert json.loads(answer.json()["choices"][0]["message"]["content"])["capital"] == "Paris"
        assert answer.json()["usage"]["prompt_tokens"] > 0


async def test_the_scraper_reads_llamacpp_queue_metrics(llama: launcher.Command) -> None:
    async with httpx.AsyncClient() as client:
        health = await Scraper(client).scrape("llamacpp-cpu", f"{llama.base_url}/metrics", 0.0)
    assert not health.degraded
    metrics = health.metrics[""]
    assert metrics.running == 0
    assert metrics.waiting == 0
