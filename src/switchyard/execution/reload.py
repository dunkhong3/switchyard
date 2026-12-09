"""Reloading the config while the gateway runs (design section 12.10, ADR 0029).

A watcher sees the config file change, and the `reload_config` function reads
it again with the gateway's environment and the command line's overrides and
works out which top-level sections changed. A section the gateway reads
afresh whenever it needs it, such as the apps, the policies or the context
settings, is applied at once, while a section it builds into objects when it
starts, such as the providers, the server or the router, keeps its old value
until a restart, which the log and the audit event both name. The config that
results passes the same semantic checks as at startup before it replaces the
old one as a single object, and one that fails keeps the old config, logs why
without the values that pydantic would quote, counts the failure and writes
an audit event.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import ValidationError
from watchfiles import awatch

from switchyard.core.config import SwitchyardConfig
from switchyard.core.config_load import load_config
from switchyard.core.errors import ConfigError
from switchyard.core.redact import redact_text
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
    if gw.config_path is None:
        return None
    try:
        loaded = await asyncio.to_thread(load_config, gw.config_path, gw.env)
        new = loaded.model_copy(update=dict(gw.config_overrides))
        applied, waiting = split_changes(gw.config, new, set(gw.router.predictors))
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


async def watch_config(gw: Gateway, *, force_polling: bool = False) -> None:
    """Reload the config whenever its file changes, watching its folder for that one name,
    because an editor often saves a file by replacing it."""
    if gw.config_path is None:
        return
    path = await asyncio.to_thread(os.path.realpath, gw.config_path)
    name = os.path.basename(path)
    async for _ in awatch(
        os.path.dirname(path),
        watch_filter=lambda _change, changed: os.path.basename(changed) == name,
        force_polling=force_polling,
    ):
        await reload_config(gw)
