"""Reloading the config while the gateway runs (design section 12.10, ADR 0029).

A watcher sees the config file change, and the `reload_config` function reads
it again with the gateway's environment and the command line's overrides and
works out which top-level sections changed, and whether the catalog file
changed too. A section the gateway reads afresh whenever it needs it, such as
the apps, the policies or the context settings, is applied at once. A section
it builds into objects when it starts, such as the providers, the server or
the router, or a changed catalog, needs a restart, so when `switchyard serve`
runs the gateway, the whole new config is checked as at startup, a new port
must be free and TLS files must exist, and then the gateway restarts itself,
keeping its state, while elsewhere the change waits for a manual restart. The
log and the audit event name what was applied and what restarted or waits. A
config that fails a check keeps the old one and logs why without the values
that pydantic would quote, counts the failure and writes an audit event. The
watcher also reads everything again on the day that a price in the catalog
changes, which no file shows.
"""

from __future__ import annotations

import asyncio
import os
import socket
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import ValidationError
from watchfiles import awatch

from switchyard.core.config import SwitchyardConfig
from switchyard.core.config_load import load_config
from switchyard.core.errors import ConfigError
from switchyard.core.redact import redact_text
from switchyard.cost.catalog import load_catalog
from switchyard.execution.validate import validate
from switchyard.routing.virtual import all_policies

if TYPE_CHECKING:
    from switchyard.execution.gateway import Gateway

# The sections a running gateway can take at once, each with the fields of it
# that are built into objects when the gateway starts, which wait for a restart.
LIVE: dict[str, tuple[str, ...]] = {
    "apps": (),
    "policies": (),
    "context": (),
    "evals": (),
    "lifecycle": (),
    "approvals": ("expiry_s",),
    "leases": ("max_ttl_s",),
    "pacing": ("eta", "soft_lambda_multiplier"),
}


@dataclass(frozen=True)
class ReloadOutcome:
    applied: tuple[str, ...]
    waiting: tuple[str, ...]
    config_hash: str
    restarting: bool = False


def preflight(old: SwitchyardConfig, new: SwitchyardConfig) -> None:
    """Refuse a server section that a restart could not start with, which is a new address
    that is already taken or a TLS file that is missing."""
    server, before = new.server, old.server
    if (server.host, server.port) != (before.host, before.port):
        family = socket.AF_INET6 if ":" in server.host else socket.AF_INET
        with socket.socket(family, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((server.host, server.port))
            except OSError as exc:
                raise ConfigError(
                    f"server {server.host}:{server.port} cannot be bound: {exc.strerror}"
                ) from exc
    for name in ("tls_certfile", "tls_keyfile"):
        path = getattr(server, name)
        if path and not os.path.isfile(path):
            raise ConfigError(f"server.{name} names a file that does not exist")


def split_changes(
    old: SwitchyardConfig, new: SwitchyardConfig, loaded_predictors: set[str]
) -> tuple[list[str], list[str]]:
    """The changed sections a running gateway can apply, and those that wait for a restart."""
    applied: list[str] = []
    waiting: list[str] = []
    for name in type(old).model_fields:
        before, after = getattr(old, name), getattr(new, name)
        if before == after:
            continue
        baked = LIVE.get(name)
        if baked is None or any(getattr(before, f) != getattr(after, f) for f in baked):
            waiting.append(name)
        elif (
            name == "policies"
            and not {p.predictor for p in all_policies(new.policies).values()} <= loaded_predictors
        ):
            # The router loads predictors when it starts, and one it lacks would
            # quietly fall back to the prior, so a policy that needs a new one waits.
            waiting.append(name)
        else:
            applied.append(name)
    return applied, waiting


def failure_reason(exc: ConfigError) -> str:
    """Why a config was refused, naming fields but never their values, which may be secrets."""
    cause = exc.__cause__
    if isinstance(cause, ValidationError):
        return "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
            for e in cause.errors(include_url=False, include_context=False, include_input=False)
        )
    return redact_text(exc.message)


async def reload_config(gw: Gateway) -> ReloadOutcome | None:
    """Read the config file again and apply what can change while the gateway runs.

    It returns what was applied and what waits for a restart, or None when the
    new config was refused and the old one stays.
    """
    if gw.config_path is None or gw.restart_pending:
        return None
    try:
        loaded = await asyncio.to_thread(load_config, gw.config_path, gw.env)
        new = loaded.model_copy(update=dict(gw.config_overrides))
        applied, waiting = split_changes(gw.config, new, set(gw.router.predictors))
        catalog = await asyncio.to_thread(load_catalog, new.catalog, gw.clock.now().date())
        if catalog.version != gw.catalog.version and "catalog" not in waiting:
            waiting.append("catalog")
        if waiting and gw.on_restart is not None and new.server.restart_on_config_change:
            # A restart builds everything from the new config, so all of it must pass now.
            report = validate(new, catalog)
            if not report.ok:
                raise ConfigError("; ".join(report.errors))
            await asyncio.to_thread(preflight, gw.config, new)
            return _restart(gw, [*applied, *waiting])
        merged = gw.config.model_copy(update={name: getattr(new, name) for name in applied})
        report = validate(merged, gw.catalog)
        if not report.ok:
            raise ConfigError("; ".join(report.errors))
    except (ConfigError, OSError) as exc:
        reason = (
            failure_reason(exc)
            if isinstance(exc, ConfigError)
            else f"the file could not be read: {type(exc).__name__}"
        )
        gw.metrics.config_reload_failures_total.inc()
        gw.log.error("config.reload_failed", error=reason)
        gw.governance.audit_append("system", "config.reload_failed", "config", {"error": reason})
        return None
    if applied:
        gw.apply_config(merged)
    outcome = ReloadOutcome(tuple(applied), tuple(waiting), gw.config_hash)
    if applied or waiting:
        details = {"applied": applied, "waiting": waiting, "config_hash": gw.config_hash}
        gw.log.info("config.reloaded", **details)
        gw.governance.audit_append("system", "config.reload", "config", details)
    return outcome


def _restart(gw: Gateway, sections: list[str]) -> ReloadOutcome:
    """Ask the process to restart, which it does once its requests finish and it has saved
    its state, and say so in the log and the audit log."""
    gw.restart_pending = True
    details = {"sections": sections}
    gw.log.warning("config.restarting", **details)
    gw.governance.audit_append("system", "config.restart", "config", details)
    assert gw.on_restart is not None
    gw.on_restart(", ".join(sections))
    return ReloadOutcome((), tuple(sections), gw.config_hash, restarting=True)


async def watch_config(
    gw: Gateway, *, force_polling: bool = False, wake_ms: int | None = None
) -> None:
    """Reload the config whenever its file or its catalog's file changes, watching each
    folder for that one name, because an editor often saves a file by replacing it."""
    if gw.config_path is None:
        return
    paths = {
        await asyncio.to_thread(os.path.realpath, str(p))
        for p in (gw.config_path, gw.config.catalog)
    }
    folders = sorted({os.path.dirname(p) for p in paths})
    due = gw.catalog.next_change
    async for changes in awatch(
        *folders,
        watch_filter=lambda _change, changed: os.path.realpath(changed) in paths,
        force_polling=force_polling,
        # Without a change it wakes up every few seconds, which is when we look at the date.
        rust_timeout=wake_ms,
        yield_on_timeout=True,
    ):
        price_changed = due is not None and gw.clock.now().date() >= due
        if price_changed:
            due = None
        if changes or price_changed:
            await reload_config(gw)
