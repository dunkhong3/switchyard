"""The audit log, an append-only record of every governing change, chained by hashes (design section 11.7).

Each row carries the hash of the row before it, and its own hash is the
SHA-256 of that previous hash followed by the canonical JSON of the row
without its hash, so changing, removing or reordering any row breaks every
hash after it. `verify` recomputes the chain and names the first broken
sequence number. Once a day the newest hash is appended to an anchor file
outside the database, so a database rewritten from scratch can still be
caught against an older copy of that file. The log is tamper-evident, not
tamper-proof, because whoever can write the database and the anchor could
rewrite both.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from switchyard.governance.store import GovernanceStore

GENESIS = "0" * 64


def row_hash(prev_hash: str, row: dict[str, Any]) -> str:
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256((prev_hash + canonical).encode()).hexdigest()


def _utc_now() -> datetime:
    return datetime.now(UTC)


class AuditLog:
    def __init__(self, store: GovernanceStore, clock: Callable[[], datetime] = _utc_now) -> None:
        self.store = store
        self.clock = clock

    def append(
        self, actor: str, action: str, obj: str, details: dict[str, Any] | None = None
    ) -> int:
        with self.store.transaction() as conn:
            last = conn.execute(
                "SELECT seq, hash FROM audit_log ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            seq = int(last["seq"]) + 1 if last else 1
            prev = str(last["hash"]) if last else GENESIS
            row = {
                "seq": seq,
                "at": self.clock().astimezone(UTC).isoformat(timespec="microseconds"),
                "actor": actor,
                "action": action,
                "object": obj,
                "details_json": json.dumps(details or {}, sort_keys=True, default=str),
                "prev_hash": prev,
            }
            conn.execute(
                "INSERT INTO audit_log (seq, at, actor, action, object, details_json, prev_hash, hash) "
                "VALUES (:seq, :at, :actor, :action, :object, :details_json, :prev_hash, :hash)",
                {**row, "hash": row_hash(prev, row)},
            )
        return seq

    def verify(self) -> int | None:
        """The first sequence number whose row no longer matches the chain, or None when all do."""
        prev = GENESIS
        expected = 1
        for r in self.store.query("SELECT * FROM audit_log ORDER BY seq"):
            row = {
                k: r[k]
                for k in ("seq", "at", "actor", "action", "object", "details_json", "prev_hash")
            }
            if r["seq"] != expected or r["prev_hash"] != prev or r["hash"] != row_hash(prev, row):
                return int(r["seq"])
            prev = str(r["hash"])
            expected += 1
        return None

    def head(self) -> tuple[int, str]:
        rows = self.store.query("SELECT seq, hash FROM audit_log ORDER BY seq DESC LIMIT 1")
        return (int(rows[0]["seq"]), str(rows[0]["hash"])) if rows else (0, GENESIS)

    def anchor(self, path: Path) -> str:
        """Append today's head to the anchor file, which lives outside the database."""
        seq, digest = self.head()
        line = f"{self.clock().astimezone(UTC).date().isoformat()} {seq} {digest}"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(line + "\n")
        return line

    def rows(self, limit: int = 100) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self.store.query("SELECT * FROM audit_log ORDER BY seq DESC LIMIT ?", (limit,))
        ]
