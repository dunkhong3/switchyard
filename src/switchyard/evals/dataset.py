"""Building a personal eval suite from an app's captured traffic (design section 14.1).

An app with `capture: true` keeps the full content of every answered request,
whatever its `store_content` says, unless its payload retention is zero.
`switchyard dataset build` reads that content back for one app and one time
window, drops exact duplicates and near duplicates, which are prompts whose
embeddings have a cosine similarity of 0.98 or more with one already kept,
comparing each request's latest turn, because an agent repeats its user's
message in every step of a session and only the tool calls and results after
it tell one step from the next, and drops private items unless the judge
model is local, because scoring a
personal suite sends both answers to the judge. What is left becomes a suite
under `datasets/personal/<app>/`, which is git-ignored and never leaves the
machine (design section 16.3), whose reference answer for each item is the
response the app actually used, and whose scorer is the pairwise judge
against that reference.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from switchyard.core.clock import utc_iso
from switchyard.core.config import SwitchyardConfig
from switchyard.core.types import (
    CanonicalRequest,
    CanonicalResponse,
    Message,
    TextPart,
    ToolResultPart,
)
from switchyard.evals.suites import PERSONAL_DIR, Item
from switchyard.execution.records import decompress
from switchyard.providers.translate.openai_chat import render_request
from switchyard.routing.embed import make_embedder
from switchyard.telemetry.ledger.db import sqlite_path

SIMILAR = 0.98


def _judge_is_local(config: SwitchyardConfig) -> bool:
    model = config.evals.judge.model
    for binding in config.bindings_for(model):
        provider = config.provider(binding.provider)
        if binding.enabled and provider is not None and provider.local:
            return True
    return False


def _rows(config: SwitchyardConfig, app: str, since: datetime) -> list[sqlite3.Row]:
    path = sqlite_path(config.storage.db_url)
    if path is None or not path.exists():
        raise FileNotFoundError(f"no SQLite ledger at {config.storage.db_url}")
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        return list(
            conn.execute(
                "SELECT r.id, r.sensitivity, r.task, p.request_zst, p.response_zst "
                "FROM requests r JOIN payloads p ON p.request_id = r.id "
                "WHERE r.app = ? AND r.received_at >= ? AND r.status = 'ok' "
                "AND p.redacted = 0 AND p.response_zst IS NOT NULL ORDER BY r.received_at",
                (app, utc_iso(since)),
            )
        )
    finally:
        conn.close()


def _said(message: Message) -> str:
    """Everything a message says, with its tool calls and the text of its tool results."""
    texts = [message.text(), *(f"{c.name}({c.arguments})" for c in message.tool_calls)]
    texts += [
        p.text
        for part in message.parts
        if isinstance(part, ToolResultPart)
        for p in part.content
        if isinstance(p, TextPart)
    ]
    return " ".join(t for t in texts if t)


def turn_text(req: CanonicalRequest) -> str:
    """The text that tells a request from others, which is its latest turn, newest message first.

    The newest messages come first because the embedder reads only the start of
    a long text, and a step's tool results are what set it apart.
    """
    users = [i for i, m in enumerate(req.messages) if m.role == "user"]
    start = users[-1] if users else 0
    return "\n".join(t for t in map(_said, reversed(req.messages[start:])) if t)


def _gold(response: CanonicalResponse) -> str:
    calls = response.message.tool_calls
    if calls:
        return json.dumps(
            [{"name": c.name, "arguments": json.loads(c.arguments or "{}")} for c in calls],
            sort_keys=True,
        )
    return response.message.text()


def build_dataset(
    config: SwitchyardConfig,
    app: str,
    since: datetime,
    out: Path = PERSONAL_DIR,
    name: str | None = None,
) -> dict[str, Any]:
    """Write a personal suite for an app and say how many items were kept and dropped, and why."""
    judge_local = _judge_is_local(config)
    embedder = make_embedder(config.router.embedder.model, config.router.embedder.threads)
    seen: set[str] = set()
    vectors: list[np.ndarray] = []
    items: list[Item] = []
    dropped: Counter[str] = Counter()
    tasks: Counter[str] = Counter()
    for row in _rows(config, app, since):
        if row["sensitivity"] == "private" and not judge_local:
            dropped["private"] += 1
            continue
        req = CanonicalRequest.model_validate(decompress(row["request_zst"]))
        resp = CanonicalResponse.model_validate(decompress(row["response_zst"]))
        body, _ = render_request(req, model=req.requested_model)
        messages = body["messages"]
        key = hashlib.sha256(
            json.dumps([messages, body.get("tools")], sort_keys=True).encode()
        ).hexdigest()
        if key in seen:
            dropped["duplicate"] += 1
            continue
        vector = embedder.embed([turn_text(req) or json.dumps(messages[-1])])[0]
        if vectors and float(np.max(np.vstack(vectors) @ vector)) >= SIMILAR:
            dropped["near_duplicate"] += 1
            continue
        seen.add(key)
        vectors.append(vector)
        task = str(row["task"] or "other")
        tasks[task] += 1
        items.append(
            Item(
                id=str(row["id"]),
                messages=messages,
                tools=body.get("tools"),
                response_format=body.get("response_format"),
                gold=_gold(resp),
                task=task,
                meta={"captured_from": app},
            )
        )
    suite_name = name or f"personal_{app}"
    folder = out / app
    folder.mkdir(parents=True, exist_ok=True)
    data = folder / "items.jsonl"
    data.write_text("".join(item.model_dump_json() + "\n" for item in items))
    suite = {
        "name": suite_name,
        "version": 1,
        "source": {"jsonl": str(data)},
        "builder": "items",
        "license": "personal traffic of this machine, never redistributed",
        "task": tasks.most_common(1)[0][0] if tasks else "other",
        "scorer": {"type": "judge_pairwise", "rubric": "pairwise_v1", "reference": "gold"},
        "acceptable": "judge in ('win', 'tie')",
        "needs": ["judge"],
        "params": {"temperature": 0, "max_output_tokens": 2048},
    }
    (folder / "suite.yaml").write_text(yaml.safe_dump(suite, sort_keys=False))
    return {
        "suite": suite_name,
        "folder": str(folder),
        "items": len(items),
        "dropped": dict(dropped),
        "judge_local": judge_local,
    }
