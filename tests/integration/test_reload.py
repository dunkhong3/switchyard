"""Reloading the config while the gateway runs (design section 12.10, ADR 0029)."""

from __future__ import annotations

import asyncio
import contextlib
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from support.gateway import CATALOG, fake_config_dict
from switchyard.cli.server_cmds import restart_hook
from switchyard.core.clock import ManualClock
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
    tmp_path: Path, *, watch: bool = False, catalog: Path | None = None
) -> AsyncIterator[tuple[Gateway, Path, dict[str, Any]]]:
    """A gateway that knows its config file, and watches it only when asked, so the tests
    that reload by hand never race a watcher."""
    raw = fake_config_dict(tmp_path)
    raw["apps"]["default"] = {"policy": "balanced"}
    if catalog is not None:
        raw["catalog"] = str(catalog)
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


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


async def test_a_change_a_running_gateway_cannot_take_restarts_it(tmp_path: Path) -> None:
    # Regression: a change to a provider, the server or the router waited for someone to
    # restart the gateway by hand, so it did nothing until then.
    async with running(tmp_path) as (gw, path, raw):
        calls: list[str] = []
        gw.on_restart = calls.append
        raw["apps"]["default"] = {"policy": "economy"}
        raw["server"] = {"port": free_port()}
        write(path, raw)
        outcome = await reload_config(gw)
        assert outcome is not None
        assert outcome.restarting
        assert outcome.waiting == ("apps", "server")
        assert calls == ["apps, server"]
        # The new process reads the new config, so this one keeps the old.
        assert gw.app_settings("default").policy == "balanced"
        (event,) = audited(gw, "config.restart")
        assert '"server"' in event["details_json"]
        # A restart already under way is not asked for again.
        assert await reload_config(gw) is None
        assert calls == ["apps, server"]


async def test_a_restart_is_refused_when_the_new_config_could_not_start(tmp_path: Path) -> None:
    async with running(tmp_path) as (gw, path, raw):
        calls: list[str] = []
        gw.on_restart = calls.append
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as taken:
            taken.bind(("127.0.0.1", 0))
            taken.listen()
            raw["server"] = {"port": int(taken.getsockname()[1])}
            write(path, raw)
            assert await reload_config(gw) is None
        raw["server"] = {"tls_certfile": str(tmp_path / "missing.pem")}
        write(path, raw)
        assert await reload_config(gw) is None
        raw["server"] = {}
        raw["models"].append({"id": "no/such-model", "provider": "fake-local"})
        write(path, raw)
        assert await reload_config(gw) is None
        assert calls == []
        reasons = [r["details_json"] for r in audited(gw, "config.reload_failed")]
        assert "cannot be bound" in reasons[0]
        assert "does not exist" in reasons[1]
        assert "no/such-model" in reasons[2]


async def test_a_changed_catalog_restarts_the_gateway_too(tmp_path: Path) -> None:
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(CATALOG.read_text())
    async with running(tmp_path, catalog=catalog) as (gw, _path, _raw):
        calls: list[str] = []
        gw.on_restart = calls.append
        catalog.write_text(CATALOG.read_text() + "\n# a price was checked again\n")
        outcome = await reload_config(gw)
        assert outcome is not None
        assert outcome.waiting == ("catalog",)
        assert calls == ["catalog"]


async def test_a_restart_can_be_left_to_a_person(tmp_path: Path) -> None:
    async with running(tmp_path) as (gw, path, raw):
        calls: list[str] = []
        gw.on_restart = calls.append
        raw["server"] = {"port": free_port(), "restart_on_config_change": False}
        write(path, raw)
        outcome = await reload_config(gw)
        assert outcome is not None
        assert (outcome.restarting, outcome.waiting) == (False, ("server",))
        assert calls == []


async def test_the_watcher_restarts_for_a_catalog_edit(tmp_path: Path) -> None:
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(CATALOG.read_text())
    async with running(tmp_path, catalog=catalog) as (gw, _path, _raw):
        calls: list[str] = []
        gw.on_restart = calls.append
        watcher = asyncio.create_task(watch_config(gw, force_polling=True))
        try:
            for n in range(40):
                catalog.write_text(CATALOG.read_text() + f"\n# edit {n}\n")
                await asyncio.sleep(0.5)
                if calls:
                    break
            assert calls == ["catalog"]
        finally:
            watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watcher


@pytest.mark.parametrize("restarts", [True, False])
async def test_the_watcher_acts_once_on_the_day_that_a_price_changes(
    tmp_path: Path, restarts: bool
) -> None:
    # Regression: a price that a provider had announced for a later day stood in a note, so a
    # gateway went on counting the old one until somebody edited the catalog.
    day = datetime(2027, 1, 1, tzinfo=UTC)
    clock = ManualClock(wall=day - timedelta(minutes=1))
    raw = fake_config_dict(tmp_path)
    raw["server"] = {"port": free_port(), "restart_on_config_change": restarts}
    path = tmp_path / "switchyard.yaml"
    write(path, raw)
    config = load_config(path, env={})
    gw = Gateway(config, load_catalog(config.catalog, clock.now().date()), clock=clock, env={})
    await gw.start()
    gw.config_path = path
    calls: list[str] = []
    gw.on_restart = calls.append

    def acted() -> list[str]:
        return calls if restarts else [e["details_json"] for e in audited(gw, "config.reload")]

    watcher = asyncio.create_task(watch_config(gw, force_polling=True, wake_ms=50))
    try:
        await asyncio.sleep(0.5)
        assert acted() == []
        clock.wall = day
        for _ in range(100):
            await asyncio.sleep(0.1)
            if acted():
                break
        await asyncio.sleep(0.5)
        # Once, and not again each time the watcher wakes up.
        assert len(acted()) == 1
        assert "catalog" in acted()[0]
    finally:
        watcher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await watcher
        await gw.stop()


def test_the_restart_hook_stops_the_server_as_ctrl_c_would() -> None:
    server = SimpleNamespace(should_exit=False)
    reason: list[str] = []
    restart_hook(server, reason)("providers")  # type: ignore[arg-type]
    assert server.should_exit is True
    assert reason == ["providers"]
