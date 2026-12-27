"""Running the Alembic migrations from code, which `switchyard db migrate` and startup both do.

A new SQLite file gets incremental auto-vacuum before its first table, and
a file is switched to WAL mode right after its migrations, while no other
connection is open (`telemetry/ledger/db.py`).
"""

from __future__ import annotations

import threading
from pathlib import Path

from alembic import command
from alembic.config import Config

from switchyard.telemetry.ledger.db import sqlite_path, sync_url, use_wal
from switchyard.telemetry.ledger.retention import prepare_new

MIGRATIONS = Path(__file__).resolve().parent.parent / "migrations"
# Alembic keeps the migration that is running in globals of its own, so two gateways that start
# at once in one process, each on a thread and a ledger of its own, have to take turns.
_ONE_AT_A_TIME = threading.Lock()


def alembic_config(db_url: str) -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", str(MIGRATIONS))
    cfg.set_main_option("sqlalchemy.url", sync_url(db_url))
    return cfg


def migrate(db_url: str, revision: str = "head") -> None:
    path = sqlite_path(db_url)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Before the first table, so freed pages can be given back later (design section 13.7).
        prepare_new(path)
    with _ONE_AT_A_TIME:
        command.upgrade(alembic_config(db_url), revision)
    if path is not None:
        use_wal(path)
