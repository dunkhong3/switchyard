"""The response cache, so re-running a suite or adding a scorer never calls a model again (design section 14.3).

Answers are keyed by the model, its upstream name, the request as sent and
the repeat index, and they keep their token counts but not their cost,
because costs are worked out again from the counts with the current
catalog, so a price change never forces a re-run.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

DEFAULT_PATH = Path("results/cache/responses.sqlite")


def cache_key(model: str, upstream: str, body: dict[str, Any], repeat: int) -> str:
    payload = json.dumps(
        {"model": model, "upstream": upstream, "body": body, "repeat": repeat},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


class ResponseCache:
    def __init__(self, path: Path = DEFAULT_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, model TEXT, body TEXT)"
        )
        self._db.commit()
        self._lock = threading.Lock()
        self.hits = 0

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT body FROM responses WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        self.hits += 1
        loaded: dict[str, Any] = json.loads(row[0])
        return loaded

    def put(self, key: str, model: str, body: dict[str, Any]) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO responses (key, model, body) VALUES (?, ?, ?)",
                (key, model, json.dumps(body, sort_keys=True)),
            )
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()
