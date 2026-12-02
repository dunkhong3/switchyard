"""Pruning the ledger by age, and giving the freed space back to the disk (design section 13.7).

Requests, with their decisions, attempts, verifier results and shadow
decisions, are kept for `storage.retention_days.requests` days, and stored
content for `storage.retention_days.payloads` days, unless an app sets its own
`payload_retention_days`, where 0 means its content is never stored at all.
Feedback, labels and the audit log are kept forever, and the audit log lives
in the governance file, which pruning never opens. Routing embeddings are
kept for `storage.retention_days.embeddings` days, and feedback outlives the
request it labels.

Deleting rows frees pages inside the file but does not shrink it, so a new
ledger is created with SQLite's incremental auto-vacuum, which lets
`incremental_vacuum` hand free pages back without rewriting the file. A
ledger made before that has auto-vacuum off, and `vacuum(full=True)`
rewrites it once to turn incremental auto-vacuum on. Rows are deleted in
small batches, each in its own short transaction, so the ledger writer is
never held up for long.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from switchyard.core.clock import utc_iso
from switchyard.core.config import AppConfig, SwitchyardConfig
from switchyard.core.config_load import resolve_app

BATCH = 500
# Every table whose rows belong to a request, deleted before the request itself.
CHILDREN = (
    "decisions",
    "verifier_results",
    "attempts",
    "payloads",
    "shadow_decisions",
    "request_embeddings",
)
INCREMENTAL = 2


@dataclass
class Pruned:
    requests: int = 0
    payloads: int = 0
    embeddings: int = 0


def app_payload_days(settings: AppConfig, default_days: int) -> int:
    """How long an app's content is kept, which is its own setting or else the storage default."""
    if "payload_retention_days" in settings.model_fields_set:
        return settings.payload_retention_days
    return default_days


def payload_days(config: SwitchyardConfig, app: str) -> int:
    settings = resolve_app(config, app if app in config.apps else "default")
    return app_payload_days(settings, config.storage.retention_days.payloads)


def _connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path, timeout=30.0, isolation_level=None)
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def prune(path: Path, config: SwitchyardConfig, now: datetime) -> Pruned:
    days = config.storage.retention_days
    out = Pruned()
    conn = _connect(path)
    try:
        old = utc_iso(now - timedelta(days=days.requests))
        while True:
            ids = [
                str(r[0])
                for r in conn.execute(
                    "SELECT id FROM requests WHERE received_at < ? LIMIT ?", (old, BATCH)
                )
            ]
            if not ids:
                break
            marks = ",".join("?" * len(ids))
            conn.execute("BEGIN IMMEDIATE")
            try:
                for table in CHILDREN:
                    conn.execute(f"DELETE FROM {table} WHERE request_id IN ({marks})", ids)
                conn.execute(f"DELETE FROM requests WHERE id IN ({marks})", ids)
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            out.requests += len(ids)
        apps = [str(r[0]) for r in conn.execute("SELECT DISTINCT app FROM requests")]
        for app in apps:
            cutoff = utc_iso(now - timedelta(days=payload_days(config, app)))
            done = conn.execute(
                "DELETE FROM payloads WHERE created_at < ? "
                "AND request_id IN (SELECT id FROM requests WHERE app = ?)",
                (cutoff, app),
            )
            out.payloads += done.rowcount
        # Content whose request is already gone falls back to the storage default.
        done = conn.execute(
            "DELETE FROM payloads WHERE created_at < ? "
            "AND request_id NOT IN (SELECT id FROM requests)",
            (utc_iso(now - timedelta(days=days.payloads)),),
        )
        out.payloads += done.rowcount
        done = conn.execute(
            "DELETE FROM request_embeddings WHERE created_at < ?",
            (utc_iso(now - timedelta(days=days.embeddings)),),
        )
        out.embeddings = done.rowcount
    finally:
        conn.close()
    return out


def auto_vacuum(path: Path) -> int:
    conn = _connect(path)
    try:
        return int(conn.execute("PRAGMA auto_vacuum").fetchone()[0])
    finally:
        conn.close()


def vacuum(path: Path, *, full: bool = False) -> int:
    """Give free pages back to the disk and return how many there were.

    The incremental form is cheap and safe while the gateway runs. The full
    form rewrites the whole file, so it needs the gateway stopped, and it
    turns incremental auto-vacuum on for a ledger made before it was the default.
    """
    conn = _connect(path)
    try:
        free = int(conn.execute("PRAGMA freelist_count").fetchone()[0])
        if full:
            conn.execute(f"PRAGMA auto_vacuum={INCREMENTAL}")
            conn.execute("VACUUM")
        else:
            conn.execute("PRAGMA incremental_vacuum")
        return free
    finally:
        conn.close()


def prepare_new(path: Path) -> None:
    """Turn incremental auto-vacuum on for a ledger file that holds no tables yet."""
    conn = _connect(path)
    try:
        if conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0] == 0:
            conn.execute(f"PRAGMA auto_vacuum={INCREMENTAL}")
            # An empty file keeps the setting only once its first page is written.
            conn.execute("VACUUM")
    finally:
        conn.close()
