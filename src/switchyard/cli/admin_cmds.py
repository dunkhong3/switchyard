"""`switchyard keys`, `switchyard db` and `switchyard config` command groups."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import typer
import yaml
from rich.console import Console
from rich.table import Table

from switchyard.cli.config_init import HEADER, machine_config
from switchyard.cli.runtime import config_path, key_store, load_all, load_env
from switchyard.core.config import SwitchyardConfig
from switchyard.core.config_load import load_config, parse_config
from switchyard.core.errors import ConfigError
from switchyard.core.redact import mask_secret
from switchyard.cost.catalog import load_catalog
from switchyard.execution.gateway import Gateway
from switchyard.execution.validate import validate
from switchyard.telemetry.ledger.migrate import migrate

console = Console()
keys_app = typer.Typer(help="Manage client and admin keys.", no_args_is_help=True)
db_app = typer.Typer(help="Manage the ledger database.", no_args_is_help=True)
config_app = typer.Typer(help="Validate and inspect config.", no_args_is_help=True)


def _gateway(config: str | None) -> Gateway:
    cfg, catalog = load_all(config)
    return Gateway(cfg, catalog)


@keys_app.command("create")
def keys_create(
    name: str = typer.Option(..., help="A label for the key"),
    app: str = typer.Option("default", help="The app requests run as"),
    allow_app: list[str] = typer.Option(
        [], help="Other apps the key may select with x-switchyard-app"
    ),
    model_glob: list[str] = typer.Option(["*"], help="Model globs the key may use"),
    scope: list[str] = typer.Option(
        ["chat", "feedback", "leases"], help="chat, feedback, leases or admin"
    ),
    budget: list[str] = typer.Option([], help="Budget IDs this key draws from"),
    output: Path | None = typer.Option(
        None, help="Write the key to this file instead of printing it"
    ),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Create a key, which is shown once and stored only as a peppered hash."""

    async def run() -> tuple[str, str]:
        gateway = _gateway(config)
        await asyncio.to_thread(migrate, gateway.config.storage.db_url)
        store = key_store(gateway)
        if store is None:
            raise typer.BadParameter("auth.mode is none, so keys are not used")
        try:
            key, record = await store.create(
                name,
                default_app=app,
                allowed_apps=tuple(allow_app),
                allowed_models=tuple(model_glob),
                scopes=tuple(scope),
                budget_ids=tuple(budget),
            )
            gateway.governance.audit_append(
                "human:cli", "key.create", record.id, {"name": name, "app": app}
            )
        finally:
            await gateway.db.dispose()
            gateway.governance.close()
        return key, record.id

    key, key_id = asyncio.run(run())
    if output is not None:
        output.write_text(key + "\n")
        output.chmod(0o600)
        typer.echo(f"created {key_id}; the key is in {output}")
    else:
        typer.echo(f"created {key_id}; this key is shown only once:")
        typer.echo(key)


@keys_app.command("list")
def keys_list(config: str | None = typer.Option(None, "--config")) -> None:
    """List keys without their hashes."""

    async def run() -> None:
        gateway = _gateway(config)
        await asyncio.to_thread(migrate, gateway.config.storage.db_url)
        store = key_store(gateway)
        records = await store.list() if store else []
        await gateway.db.dispose()
        table = Table("id", "name", "app", "scopes", "created", "revoked")
        for r in records:
            table.add_row(
                r.id, r.name, r.default_app, ",".join(r.scopes), r.created_at, r.revoked_at or ""
            )
        console.print(table)

    asyncio.run(run())


@keys_app.command("revoke")
def keys_revoke(key_id: str, config: str | None = typer.Option(None, "--config")) -> None:
    """Revoke a key; a running gateway stops accepting it within a few seconds."""

    async def run() -> bool:
        gateway = _gateway(config)
        store = key_store(gateway)
        done = await store.revoke(key_id) if store else False
        if done:
            gateway.governance.audit_append("human:cli", "key.revoke", key_id)
        await gateway.db.dispose()
        gateway.governance.close()
        return done

    if not asyncio.run(run()):
        typer.echo(f"no live key {key_id}", err=True)
        raise typer.Exit(1)
    typer.echo(f"revoked {key_id}")


@db_app.command("migrate")
def db_migrate(config: str | None = typer.Option(None, "--config")) -> None:
    """Apply every Alembic migration to the configured database."""
    load_env()
    try:
        cfg = load_config(config_path(config))
    except ConfigError as exc:
        typer.echo(f"config error: {exc.message}", err=True)
        raise typer.Exit(2) from exc
    migrate(cfg.storage.db_url)
    typer.echo("database is at the latest migration")


@config_app.command("init")
def config_init(
    out: Path = typer.Option(Path("config/switchyard.yaml"), help="Where to write the config"),
    example: Path = typer.Option(Path("config/switchyard.example.yaml"), help="The starting point"),
    force: bool = typer.Option(False, "--force", help="Replace an existing file"),
) -> None:
    """Write a config for this machine, with the providers whose keys are set and the local models on disk."""
    if out.exists() and not force:
        raise typer.BadParameter(f"{out} exists, so pass --force to replace it")
    load_env()
    raw_example = yaml.safe_load(example.read_text())
    catalog = load_catalog(raw_example["catalog"])
    raw, notes = machine_config(raw_example, os.environ, catalog)
    text = HEADER + yaml.safe_dump(raw, sort_keys=False)
    try:
        cfg = parse_config(yaml.safe_load(text), env=os.environ)
    except ConfigError as exc:
        typer.echo(f"config error: {exc.message}", err=True)
        raise typer.Exit(2) from exc
    report = validate(cfg, catalog)
    if report.errors:
        for error in report.errors:
            typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    for note in notes:
        typer.echo(note)
    typer.echo(f"wrote {out}")


@config_app.command("validate")
def config_validate(config: str | None = typer.Option(None, "--config")) -> None:
    """Run the schema and every semantic check."""
    load_all(config)
    typer.echo("config is valid")


@config_app.command("show")
def config_show(config: str | None = typer.Option(None, "--config")) -> None:
    """Print the loaded config with every secret masked to its last four characters."""
    cfg, _ = load_all(config)
    dumped = cfg.model_dump(mode="python", by_alias=True)
    for provider, raw in zip(cfg.providers, dumped["providers"], strict=True):
        raw["api_key"] = (
            mask_secret(provider.api_key.get_secret_value()) if provider.api_key else None
        )
    token = cfg.telemetry.metrics.bearer_token
    dumped["telemetry"]["metrics"]["bearer_token"] = (
        mask_secret(token.get_secret_value()) if token else None
    )
    secret = cfg.approvals.notify.hmac_secret
    dumped["approvals"]["notify"]["hmac_secret"] = (
        mask_secret(secret.get_secret_value()) if secret else None
    )
    typer.echo(yaml.safe_dump(json.loads(json.dumps(dumped, default=str)), sort_keys=False))


@config_app.command("schema")
def config_schema() -> None:
    """Print the config's JSON Schema."""
    typer.echo(json.dumps(SwitchyardConfig.model_json_schema(by_alias=True), indent=2))


def env_has(name: str) -> bool:
    return bool(os.environ.get(name))
