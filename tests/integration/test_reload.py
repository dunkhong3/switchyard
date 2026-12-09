"""Reloading the config while the gateway runs (design section 12.10, ADR 0029)."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import yaml

from support.gateway import fake_config_dict
from switchyard.core.config_load import load_config
from switchyard.cost.catalog import load_catalog
from switchyard.execution.gateway import Gateway
from switchyard.execution.reload import reload_config, watch_config

# Not a real key, only a value that an error message must never quote.
PLANTED = "planted-value-not-a-secret-4417"  # pragma: allowlist secret


def write(path: Path, raw: dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(raw, sort_keys=False))


@asynccontextmanager
async def running(
    tmp_path: Path, *, watch: bool = False
) -> AsyncIterator[tuple[Gateway, Path, dict[str, Any]]]:
    """A gateway that knows its config file, and watches it only when asked, so the tests
    that reload by hand never race a watcher."""
    raw = fake_config_dict(tmp_path)
    raw["apps"]["default"] = {"policy": "balanced"}
    path = tmp_path / "switchyard.yaml"
    write(path, raw)
    config = load_config(path, env={})
    gw = Gateway(config, load_catalog(config.catalog), env={}, config_path=path if watch else None)
    await gw.start()
    gw.config_path = path
    try:
        yield gw, path, raw
    finally:
        await gw.stop()


def audited(gw: Gateway, action: str) -> list[dict[str, Any]]:
    return [
        dict(r)
        for r in gw.governance.store.query(
            "SELECT action, details_json FROM audit_log WHERE action = ?", (action,)
        )
    ]


async def test_a_reload_applies_what_it_can_and_names_what_waits(tmp_path: Path) -> None:
    # Regression: a changed config needed a restart, so nothing in it took effect while the
    # gateway ran and the counter of failed reloads always read zero.
    async with running(tmp_path) as (gw, path, raw):
        before = gw.config_hash
        assert gw.app_settings("default").policy == "balanced"
        raw["apps"]["default"] = {"policy": "economy"}
        raw["context"] = {"transformed_quality_penalty": 0.1}
        raw["server"] = {"port": 9999}
        write(path, raw)
        outcome = await reload_config(gw)
        assert outcome is not None
        assert (outcome.applied, outcome.waiting) == (("apps", "context"), ("server",))
        assert gw.app_settings("default").policy == "economy"
        assert gw.governance.config is gw.config
        assert gw.config.context.transformed_quality_penalty == 0.1
        # The server is built when the gateway starts, so its port waits for a restart.
        assert gw.config.server.port != 9999
        assert gw.config_hash != before
        (event,) = audited(gw, "config.reload")
        assert '"waiting": ["server"]' in event["details_json"]
        # The file still asks for another port, which a later reload names again.
        again = await reload_config(gw)
        assert again is not None
        assert (again.applied, again.waiting) == ((), ("server",))
        # Once the file matches what runs, a reload applies and records nothing.
        del raw["server"]
        write(path, raw)
        unchanged = await reload_config(gw)
        assert unchanged is not None
        assert (unchanged.applied, unchanged.waiting) == ((), ())
        assert len(audited(gw, "config.reload")) == 2


async def test_the_command_line_overrides_outlast_a_reload(tmp_path: Path) -> None:
    async with running(tmp_path) as (gw, path, raw):
        moved = gw.config.server.model_copy(update={"port": 9123})
        gw.config = gw.config.model_copy(update={"server": moved})
        gw.config_overrides = {"server": moved}
        raw["apps"]["default"] = {"policy": "economy"}
        write(path, raw)
        outcome = await reload_config(gw)
        assert outcome is not None
        assert (outcome.applied, outcome.waiting) == (("apps",), ())
        assert gw.config.server.port == 9123


async def test_a_refused_config_keeps_the_old_one(tmp_path: Path) -> None:
    async with running(tmp_path) as (gw, path, raw):
        old = gw.config
        raw["apps"]["default"] = {"policy": "no-such-policy"}
        write(path, raw)
        assert await reload_config(gw) is None
        path.write_text("apps: [this is not a mapping")
        assert await reload_config(gw) is None
        raw["apps"]["default"] = {"policy": "balanced"}
        raw["providers"][0]["note"] = PLANTED
        write(path, raw)
        assert await reload_config(gw) is None
        assert gw.config is old
        assert gw.metrics.config_reload_failures_total._value.get() == 3  # pyright: ignore[reportPrivateUsage]
        failures = audited(gw, "config.reload_failed")
        assert len(failures) == 3
        assert "no-such-policy" in failures[0]["details_json"]
        assert "is not valid YAML at line 1" in failures[1]["details_json"]
        # Pydantic quotes the value it refused, which might be a key, so the reason never does.
        assert "providers.0.note" in failures[2]["details_json"]
        assert PLANTED not in str(failures)


async def test_a_policy_that_needs_an_unloaded_predictor_waits(tmp_path: Path) -> None:
    async with running(tmp_path) as (gw, path, raw):
        raw["policies"] = {"mine": {"type": "utility", "predictor": "knn-v1"}}
        write(path, raw)
        outcome = await reload_config(gw)
        assert outcome is not None
        assert outcome.waiting == ("policies",)
        assert "mine" not in gw.config.policies


async def test_the_watcher_reloads_when_the_file_changes(tmp_path: Path) -> None:
    # The gateway starts the watcher itself when it knows its config file. A watcher may
    # take its first look at the folder after a quick write, so the test writes until the
    # reload shows, which on any working watcher takes about a second.
    async with running(tmp_path, watch=True) as (gw, path, raw):
        raw["apps"]["default"] = {"policy": "economy"}
        for _ in range(40):
            write(path, raw)
            await asyncio.sleep(0.5)
            if gw.app_settings("default").policy == "economy":
                break
        assert gw.app_settings("default").policy == "economy"


async def test_a_polling_watcher_reloads_too(tmp_path: Path) -> None:
    async with running(tmp_path) as (gw, path, raw):
        watcher = asyncio.create_task(watch_config(gw, force_polling=True))
        try:
            raw["apps"]["default"] = {"policy": "economy"}
            for _ in range(40):
                write(path, raw)
                await asyncio.sleep(0.5)
                if gw.app_settings("default").policy == "economy":
                    break
            assert gw.app_settings("default").policy == "economy"
        finally:
            watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watcher
