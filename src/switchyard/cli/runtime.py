"""Shared CLI plumbing, which loads `.env`, the config and the catalog, and builds a gateway."""

from __future__ import annotations

import os
from pathlib import Path

import typer
from dotenv import load_dotenv

from switchyard.api.keys import KeyStore
from switchyard.core.config import SwitchyardConfig
from switchyard.core.config_load import load_config
from switchyard.core.errors import ConfigError
from switchyard.cost.catalog import Catalog, load_catalog
from switchyard.execution.gateway import Gateway
from switchyard.execution.validate import validate

DEFAULT_CONFIG = "config/switchyard.yaml"


def load_env() -> None:
    """Read `.env` into the environment without overriding anything already set."""
    load_dotenv(Path(".env"), override=False)


def config_path(path: str | None) -> str:
    return path or os.environ.get("SWITCHYARD_CONFIG") or DEFAULT_CONFIG


def load_all(path: str | None) -> tuple[SwitchyardConfig, Catalog]:
    load_env()
    try:
        config = load_config(config_path(path))
        catalog = load_catalog(config.catalog)
    except ConfigError as exc:
        typer.echo(f"config error: {exc.message}", err=True)
        raise typer.Exit(2) from exc
    report = validate(config, catalog)
    for warning in report.warnings:
        typer.echo(f"warning: {warning}", err=True)
    if not report.ok:
        for error in report.errors:
            typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2)
    return config, catalog


def key_store(gateway: Gateway) -> KeyStore | None:
    if gateway.config.auth.mode == "none":
        return None
    pepper = os.environ.get("SWITCHYARD_KEY_PEPPER", "")
    if not pepper:
        typer.echo("error: SWITCHYARD_KEY_PEPPER is not set; run make setup", err=True)
        raise typer.Exit(2)
    return KeyStore(gateway.db, pepper=pepper, clock=gateway.clock, ids=gateway.ids)
