"""Exporting the ledger to Parquet, one folder for each day, for training and for DuckDB (design section 13.7).

Parquet is a column-oriented file format that DuckDB, pandas and most data
tools read directly. Each table is written under `<out>/<table>/date=<day>/`,
which is the 'hive' layout that DuckDB reads as a `date` column, and every row
is filed under the day its request arrived, so a request and its attempts
land in the same folder. Exporting a day again replaces that day's files, so
the nightly job can run twice without doubling anything. Stored content is
not exported, because it may hold private prompts and is kept for a shorter
time than the rows that describe it.
"""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.dataset as ds

DAY = "substr(r.received_at, 1, 10) AS date"
WINDOW = "r.received_at >= ? AND r.received_at < ?"
QUERIES = {
    "requests": f"SELECT r.*, {DAY} FROM requests r WHERE {WINDOW}",
    "decisions": f"SELECT t.*, {DAY} FROM decisions t JOIN requests r ON r.id = t.request_id WHERE {WINDOW}",
    "attempts": f"SELECT t.*, {DAY} FROM attempts t JOIN requests r ON r.id = t.request_id WHERE {WINDOW}",
    "verifier_results": f"SELECT t.*, {DAY} FROM verifier_results t JOIN requests r ON r.id = t.request_id WHERE {WINDOW}",
    "shadow_decisions": f"SELECT t.*, {DAY} FROM shadow_decisions t JOIN requests r ON r.id = t.request_id WHERE {WINDOW}",
    "feedback": f"SELECT t.*, {DAY} FROM feedback t JOIN requests r ON r.id = t.request_id WHERE {WINDOW}",
    "request_embeddings": f"SELECT t.*, {DAY} FROM request_embeddings t JOIN requests r ON r.id = t.request_id WHERE {WINDOW}",
}


def _bound(day: date) -> str:
    return f"{day.isoformat()}T00:00:00.000Z"


def export(path: Path, out: Path, since: date, until: date | None = None) -> dict[str, int]:
    """Write every day from `since` up to but not including `until` (tomorrow by default), and count the rows."""
    end = until or date.today() + timedelta(days=1)
    counts: dict[str, int] = {}
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        for name, sql in QUERIES.items():
            cursor = conn.execute(sql, (_bound(since), _bound(end)))
            names = [d[0] for d in cursor.description]
            rows = cursor.fetchall()
            counts[name] = len(rows)
            if not rows:
                continue
            columns = list(zip(*rows, strict=True))
            table = pa.table({n: list(c) for n, c in zip(names, columns, strict=True)})
            ds.write_dataset(
                table,
                base_dir=out / name,
                format="parquet",
                partitioning=ds.partitioning(pa.schema([("date", pa.string())]), flavor="hive"),
                existing_data_behavior="delete_matching",
                basename_template="part-{i}.parquet",
            )
    finally:
        conn.close()
    return counts
