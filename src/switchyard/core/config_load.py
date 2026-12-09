"""Loading the deployment config, with interpolation, overrides and app resolution.

Precedence, lowest first, is code defaults, then the YAML file, then
environment overrides named `SWITCHYARD__<SECTION>__<KEY>`, then CLI flags,
which callers apply to the loaded object (design section 18.1). Secrets enter
only through `${env:NAME}` or `${env:NAME:-default}` references, and a
missing variable is an error naming the key, unless its provider is disabled.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import yaml
from pydantic import ValidationError

from switchyard.core.config import AppConfig, SwitchyardConfig
from switchyard.core.errors import ConfigError

_ENV_REF = re.compile(r"\$\{env:([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_OVERRIDE_PREFIX = "SWITCHYARD__"


def interpolate(node: Any, env: Mapping[str, str], path: str = "", lenient: bool = False) -> Any:
    """Replace `${env:...}` references everywhere in a parsed YAML tree.

    A string that is nothing but one reference, and resolves to an empty
    value, becomes None, so an optional setting such as a webhook URL can be
    switched off by leaving its variable unset.
    """
    if isinstance(node, str):
        return _interpolate_str(node, env, path, lenient)
    if isinstance(node, list):
        items = cast(list[Any], node)
        out: list[Any] = []
        for i, item in enumerate(items):
            child_lenient = lenient or (isinstance(item, dict) and _disabled(cast(Any, item)))
            out.append(interpolate(item, env, f"{path}[{i}]", child_lenient))
        return out
    if isinstance(node, dict):
        mapping = cast(dict[str, Any], node)
        return {
            k: interpolate(v, env, f"{path}.{k}" if path else k, lenient)
            for k, v in mapping.items()
        }
    return node


def _disabled(item: dict[str, Any]) -> bool:
    return item.get("enabled") is False


def _interpolate_str(text: str, env: Mapping[str, str], path: str, lenient: bool) -> Any:
    missing: list[str] = []

    def sub(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        value = env.get(name, "")
        if value != "":
            return value
        if default is not None:
            return default
        missing.append(name)
        return ""

    result = _ENV_REF.sub(sub, text)
    if missing and not lenient:
        names = ", ".join(missing)
        raise ConfigError(f"{path} needs environment variable {names}, which is not set", key=path)
    if _ENV_REF.fullmatch(text) and result == "":
        return None
    return result


def apply_overrides(raw: dict[str, Any], env: Mapping[str, str]) -> dict[str, Any]:
    """Apply `SWITCHYARD__SECTION__KEY=value` overrides, with values parsed as YAML scalars."""
    for name, value in env.items():
        if not name.startswith(_OVERRIDE_PREFIX):
            continue
        parts = [p.lower() for p in name[len(_OVERRIDE_PREFIX) :].split("__") if p]
        if not parts:
            continue
        node = raw
        for part in parts[:-1]:
            child = node.get(part)
            if not isinstance(child, dict):
                child = {}
                node[part] = child
            node = cast(dict[str, Any], child)
        node[parts[-1]] = yaml.safe_load(value)
    return raw


def deep_merge(base: Mapping[str, Any], top: Mapping[str, Any]) -> dict[str, Any]:
    """Merge `top` over `base`, recursing into nested mappings and replacing everything else."""
    merged: dict[str, Any] = dict(base)
    for key, value in top.items():
        current = merged.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            merged[key] = deep_merge(
                cast(Mapping[str, Any], current), cast(Mapping[str, Any], value)
            )
        else:
            merged[key] = value
    return merged


def parse_config(raw: Mapping[str, Any], env: Mapping[str, str] | None = None) -> SwitchyardConfig:
    """Build a validated config from an already parsed YAML tree."""
    env = dict(os.environ) if env is None else env
    tree = apply_overrides(cast(dict[str, Any], interpolate(dict(raw), env)), env)
    try:
        config = SwitchyardConfig.model_validate(tree)
    except ValidationError as exc:
        raise ConfigError(f"config is invalid: {exc}") from exc
    for name in config.apps:
        resolve_app(config, name)
    return config


def load_config(path: str | Path, env: Mapping[str, str] | None = None) -> SwitchyardConfig:
    """Read, interpolate, override and validate a config file."""
    file = Path(path)
    if not file.is_file():
        raise ConfigError(f"config file {file} does not exist", key=str(file))
    try:
        loaded: Any = yaml.safe_load(file.read_text()) or {}
    except yaml.YAMLError as exc:
        # PyYAML's own message quotes the line it stopped at, which may hold a key.
        mark = getattr(exc, "problem_mark", None)
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
        problem = getattr(exc, "problem", None) or "it could not be parsed"
        raise ConfigError(f"config file {file} is not valid YAML{where}: {problem}") from exc
    if not isinstance(loaded, dict):
        raise ConfigError(f"config file {file} must hold a mapping at the top level")
    return parse_config(cast(dict[str, Any], loaded), env)


def resolve_app(config: SwitchyardConfig, name: str) -> AppConfig:
    """Return an app's settings, which are code defaults, then `apps.default`, then the app's own."""
    default = config.apps.get("default", {})
    own = config.apps.get(name, {}) if name != "default" else {}
    try:
        return AppConfig.model_validate(deep_merge(default, own))
    except ValidationError as exc:
        raise ConfigError(f"apps.{name} is invalid: {exc}", key=f"apps.{name}") from exc


def config_hash(config: SwitchyardConfig) -> str:
    """Hash the config's canonical JSON with secrets masked, so the hash never depends on a key."""
    dumped = config.model_dump(mode="json", by_alias=True)
    text = json.dumps(dumped, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:12]
