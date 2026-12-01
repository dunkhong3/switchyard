from __future__ import annotations

from pathlib import Path

import httpx

from switchyard.cli.eval_cmds import smoke_config
from switchyard.cost.catalog import load_catalog
from switchyard.evals.runner import Runner, RunSettings

REPLY = {
    "choices": [{"message": {"role": "assistant", "content": "positive"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
}


async def test_back_pressure_is_waited_out_rather_than_recorded_as_an_error(tmp_path: Path) -> None:
    """Regression test, since a 503 from a busy gateway used to end the cell with an error."""
    answers = [
        httpx.Response(503, headers={"retry-after": "0"}, json={}),
        httpx.Response(200, json=REPLY),
    ]
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["x-switchyard-app"])
        return answers.pop(0)

    config = smoke_config(tmp_path)
    settings = RunSettings(
        suites=[],
        models=[],
        out_dir=tmp_path,
        cache_path=tmp_path / "c.sqlite",
        spend_path=tmp_path / "s.json",
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://gw"
    ) as client:
        runner = Runner(settings, config, load_catalog(config.catalog), client, {})
        body = {"model": "fake/small", "messages": [{"role": "user", "content": "hi"}]}
        record, cached = await runner.call("fake/small", body, 0)
    assert record["text"] == "positive"
    assert not cached
    assert seen == ["eval", "eval"]
