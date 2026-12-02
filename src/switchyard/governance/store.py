"""The dedicated database that governance writes through (design section 11.2, ADR 0005).

Budget events, approvals, leases, policy versions and the audit log must be
on disk before the request or decision they record goes ahead, so they skip
the ledger writer's queue and go through one synchronous SQLite connection
of their own, in short transactions that take the write lock at once. They
live in a file of their own beside the ledger, because the ledger writer
holds its file's write lock across awaits, and a synchronous write on the
event loop waiting for that lock would stop the very loop that lets the
writer finish. The store creates its tables on first use, in WAL mode, and
a store without a path keeps them in memory, which is what unit tests use.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine

from switchyard.telemetry.ledger.schema import governance_metadata


def governance_path(ledger: Path | None) -> Path | None:
    """The governance file beside a ledger file, such as `var/switchyard.governance.db`."""
    if ledger is None:
        return None
    return ledger.with_name(f"{ledger.stem}.governance{ledger.suffix or '.db'}")


class GovernanceStore:
    """A connection opened on first use, so building the store touches no file."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._conn: sqlite3.Connection | None = None

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                str(self.path) if self.path is not None else ":memory:",
                isolation_level=None,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=5000")
            if self.path is not None and conn.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                conn.execute("PRAGMA journal_mode=WAL")
            engine = create_engine("sqlite://", creator=lambda: conn)
            governance_metadata.create_all(engine, checkfirst=True)
            self._conn = conn
        return self._conn

    @contextmanager
    def transaction(self) -> Generator[sqlite3.Connection]:
        """One write transaction, which takes the write lock at once so it never upgrades midway."""
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield self.conn
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        self.conn.execute("COMMIT")

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        return list(self.conn.execute(sql, params).fetchall())

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
