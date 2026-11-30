"""Running the Alembic migrations from code, which `switchyard db migrate` and startup both do."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config

from switchyard.telemetry.ledger.db import sqlite_path, sync_url

MIGRATIONS = Path(__file__).resolve().parent.parent / "migrations"


def alembic_config(db_url: str) -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", str(MIGRATIONS))
    cfg.set_main_option("sqlalchemy.url", sync_url(db_url))
    return cfg


def migrate(db_url: str, revision: str = "head") -> None:
    path = sqlite_path(db_url)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
    command.upgrade(alembic_config(db_url), revision)
