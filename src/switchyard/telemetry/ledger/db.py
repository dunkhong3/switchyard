"""Opening the ledger database with the pragmas design section 13.1 asks for.

SQLite runs in WAL mode, which lets readers work while one writer appends,
with `synchronous=NORMAL`, foreign keys on and a five-second busy timeout.
The switch to WAL is made once, when the migrations run and no other
connection is open, because the mode stays with the file and switching it
fails at once while another connection is writing. A new connection only
checks the mode, and switches it only for a file that was never migrated.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine


def sqlite_path(db_url: str) -> Path | None:
    """The file behind a SQLite URL, or None for anything else, such as an in-memory database."""
    for prefix in ("sqlite+aiosqlite:///", "sqlite:///"):
        if db_url.startswith(prefix):
            rest = db_url[len(prefix) :]
            return None if rest in ("", ":memory:") else Path(rest)
    return None


def sync_url(db_url: str) -> str:
    """The synchronous driver URL for a database, which Alembic needs."""
    return db_url.replace("sqlite+aiosqlite://", "sqlite://").replace(
        "postgresql+asyncpg://", "postgresql://"
    )


def _set_pragmas(dbapi_connection: Any, _record: Any) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA busy_timeout=5000")
    cursor.execute("PRAGMA journal_mode")
    if str(cursor.fetchone()[0]).lower() != "wal":
        cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def use_wal(path: Path) -> None:
    """Switch a SQLite file to WAL mode, which lasts, and fail loudly when SQLite keeps the old mode."""
    conn = sqlite3.connect(path, isolation_level=None)
    try:
        mode = str(conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]).lower()
    finally:
        conn.close()
    if mode != "wal":
        raise RuntimeError(f"{path} stayed in {mode} journal mode instead of WAL")


def make_engine(db_url: str) -> AsyncEngine:
    path = sqlite_path(db_url)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_async_engine(db_url)
    if db_url.startswith("sqlite"):
        event.listen(engine.sync_engine, "connect", _set_pragmas)
    return engine
