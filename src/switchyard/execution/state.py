"""What the gateway keeps between restarts, saved every few seconds and read back when it starts.

Sessions, compaction checkpoints, cached answers, what the gateway knows the
roles of each app by and a few small learned or daily values live in memory
while the gateway runs, and the stores that hold them remember what changed,
so the `save_state` function writes just that to the ledger database every
`storage.state_flush_s` seconds and once more when the gateway stops, and the
`load_state` function reads it back when the gateway starts (design sections
7.2, 9.3, 9.5, 9.6 and 12.10). The stores keep
their times on the monotonic clock, which starts again with each boot, so the
tables hold wall times, and each time moves between the two clocks by its
age. Cached answers and checkpoint summaries are content, so they are kept on
disk only for apps that store full content, and nothing that has outlived its
lifetime is read back.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
from sqlalchemy import bindparam, delete, insert, select

from switchyard.cache.responses import SemanticEntry
from switchyard.context.compaction import PROMPT_VERSION
from switchyard.context.fitter import Checkpoint
from switchyard.context.sessions import Draw, ModelPrefix, Session
from switchyard.core.clock import utc_iso
from switchyard.core.types import CanonicalResponse
from switchyard.execution.records import compress, decompress
from switchyard.execution.roles import LAST
from switchyard.routing.recognize import Known, Text
from switchyard.telemetry.ledger.schema import (
    cache_entries,
    compactions,
    gateway_state,
    prompt_roles,
    sessions,
)

if TYPE_CHECKING:
    from switchyard.execution.gateway import Gateway


class Clocks:
    """One reading of both clocks, which moves a time from one to the other by its age."""

    def __init__(self, gw: Gateway) -> None:
        self.mono = gw.clock.monotonic()
        self.wall = gw.clock.now().timestamp()

    def to_wall(self, t: float) -> float:
        return self.wall - (self.mono - t)

    def to_mono(self, wall: float) -> float:
        return self.mono - (self.wall - wall)


def _iso(wall: float) -> str:
    return utc_iso(datetime.fromtimestamp(wall, UTC))


def _epoch(iso: str) -> float:
    return datetime.fromisoformat(iso).timestamp()


def session_row(session: Session, clocks: Clocks) -> dict[str, Any]:
    state = {
        "models": {
            model: {
                "sent_at": clocks.to_wall(prefix.sent_at),
                "hashes": prefix.hashes,
                "tokens": prefix.tokens,
            }
            for model, prefix in session.models.items()
        },
        "times": [clocks.to_wall(t) for t in session.times],
        "escalation": {
            "to": session.escalated_to,
            "at": session.escalated_at,
            "reasons": session.escalation_reasons,
            "baseline": session.trouble_baseline,
        },
        "retries": session.retries,
        "last_request_id": session.last_request_id,
        "last_digest": session.last_digest,
        "draw": asdict(session.draw) if session.draw is not None else None,
        "roles": session.roles,
    }
    return {
        "key": session.key,
        "app": session.app,
        "created_at": _iso(clocks.to_wall(session.created)),
        "last_seen_at": _iso(clocks.to_wall(session.last_seen)),
        "turns": session.turns,
        "current_model": session.current_model,
        "current_family": session.current_family,
        "state_json": json.dumps(state, separators=(",", ":")),
    }


def session_of(row: Mapping[Any, Any], clocks: Clocks) -> Session:
    state = json.loads(row["state_json"])
    session = Session(
        key=row["key"],
        app=row["app"],
        created=clocks.to_mono(_epoch(row["created_at"])),
        last_seen=clocks.to_mono(_epoch(row["last_seen_at"])),
        turns=row["turns"],
        current_model=row["current_model"],
        current_family=row["current_family"],
    )
    for model, sent in state.get("models", {}).items():
        session.models[model] = ModelPrefix(
            clocks.to_mono(sent["sent_at"]), list(sent["hashes"]), list(sent["tokens"])
        )
    session.times.extend(clocks.to_mono(t) for t in state.get("times", []))
    escalation = state.get("escalation") or {}
    session.escalated_to = escalation.get("to")
    session.escalated_at = escalation.get("at")
    session.escalation_reasons = list(escalation.get("reasons") or [])
    session.trouble_baseline = dict(escalation.get("baseline") or {})
    session.retries = int(state.get("retries", 0))
    session.last_request_id = state.get("last_request_id")
    session.last_digest = state.get("last_digest")
    if (draw := state.get("draw")) is not None:
        session.draw = Draw(float(draw["epsilon"]), tuple(draw["pool"]), draw["model"])
    session.roles = dict(state.get("roles") or {})
    return session


def role_row(role: Known) -> dict[str, Any]:
    state = {
        "prompts": role.prompts,
        "last": role.last,
        "sessions": role.sessions,
        "apart": role.apart,
        "sure": role.sure,
        "home": role.home.id if role.home is not None else None,
        "counts_there": role.counts_there,
    }
    return {
        "app": role.app,
        "role": role.id,
        "tools": role.tools,
        "runs": role.text.runs.tobytes(),
        "state_json": json.dumps(state, separators=(",", ":")),
        "used": role.used,
    }


def role_of_row(row: Mapping[Any, Any]) -> tuple[Known, str | None]:
    """A role that an earlier run saved, and the name of the one that it waits at."""
    state = json.loads(row["state_json"])
    home = state.pop("home")
    runs = np.frombuffer(row["runs"], dtype=np.uint64).copy()
    return Known(row["app"], row["role"], row["tools"], Text(runs), **state, used=row["used"]), home


def _small_values(gw: Gateway) -> dict[str, str]:
    """The learned and daily values, as JSON by name, which are saved only when they change."""
    audit = gw.audit_budget
    values: dict[str, Any] = {
        "hit_model": [[k, b, total, n] for (k, b), (total, n) in sorted(gw.hit_model.seen.items())],
        "audit_budget": {
            "day": audit.day.isoformat() if audit.day else None,
            "spent_nusd": audit.spent_nusd,
        },
        "roles": gw.roles.saved(),
        "new_roles": gw.new_roles.saved(),
    }
    return {
        name: json.dumps(v, sort_keys=True, separators=(",", ":")) for name, v in values.items()
    }


def _restore_small(gw: Gateway, name: str, value: Any) -> None:
    if name == "hit_model":
        gw.hit_model.seen = {(str(k), int(b)): (float(t), int(n)) for k, b, t, n in value}
    elif name == "audit_budget":
        gw.audit_budget.day = date.fromisoformat(value["day"]) if value["day"] else None
        gw.audit_budget.spent_nusd = int(value["spent_nusd"])
    elif name == "roles":
        gw.roles.restore(value)
    elif name == "new_roles":
        gw.new_roles.restore(value)
        for app, last in gw.new_roles.apps.items():
            gw.metrics.new_roles_ratio.labels(app).set(last.new / LAST)


def _entry_row(
    key: str, kind: str, app: str, response: CanonicalResponse, created: str, **extra: Any
) -> dict[str, Any]:
    blob = compress(response.model_dump(mode="json"))
    row = {"key": key, "kind": kind, "scope": None, "app": app, "request_id": None}
    row |= {"text": None, "vector": None, "response": blob, "size": len(blob)}
    return {**row, "created_at": created, **extra}


async def save_state(gw: Gateway) -> None:
    """Write what changed since the last save, and drop what has outlived its lifetime."""
    clocks = Clocks(gw)
    now = _iso(clocks.wall)
    session_rows = [
        session_row(s, clocks)
        for key in sorted(gw.sessions.dirty)
        if (s := gw.sessions.peek(key)) is not None
    ]
    gw.sessions.dirty.clear()
    replaced: list[str] = []
    checkpoint_rows: list[dict[str, Any]] = []
    for key in sorted(gw.compactions.dirty):
        owner = gw.sessions.peek(key)
        if owner is None or gw.app_settings(owner.app).store_content != "full":
            continue
        replaced.append(key)
        checkpoint_rows += [
            {
                "session_key": key,
                "span_start": c.start,
                "span_end": c.end,
                "span_hash": c.span_hash,
                "prompt_version": PROMPT_VERSION,
                "summary": c.summary,
                "created_at": now,
            }
            for c in gw.compactions.checkpoints(key)
        ]
    gw.compactions.dirty.clear()
    entry_rows: list[dict[str, Any]] = []
    for key, app in gw.exact_cache.unsaved.items():
        if (found := gw.exact_cache.entry(key)) is not None:
            created, response = found
            entry_rows.append(
                _entry_row(key, "exact", app, response, _iso(clocks.to_wall(created)))
            )
    gw.exact_cache.unsaved.clear()
    for scope, entry, app in gw.semantic_cache.unsaved:
        entry_rows.append(
            _entry_row(
                f"{scope}:{entry.request_id}",
                "semantic",
                app,
                entry.response,
                _iso(clocks.to_wall(entry.created)),
                scope=scope,
                request_id=entry.request_id,
                text=entry.text,
                vector=np.asarray(entry.vector, dtype=np.float32).tobytes(),
            )
        )
    gw.semantic_cache.unsaved.clear()
    changed, gone = gw.recognizer.unsaved()
    # Without a secret, whoever reads the hashes of a prompt can find out its words by trying, so an
    # app that does not store its full content keeps them in memory then.
    role_rows = [
        role_row(r)
        for r in changed
        if gw.recognizer.secret or gw.app_settings(r.app).store_content == "full"
    ]
    small = {n: v for n, v in _small_values(gw).items() if gw.saved_state.get(n) != v}
    oldest_session = _iso(clocks.wall - max(gw.sessions.explicit_ttl_s, gw.sessions.implicit_ttl_s))
    async with gw.db.begin() as conn:
        if session_rows:
            keys = [r["key"] for r in session_rows]
            await conn.execute(delete(sessions).where(sessions.c.key.in_(keys)))
            await conn.execute(insert(sessions), session_rows)
        if replaced:
            await conn.execute(delete(compactions).where(compactions.c.session_key.in_(replaced)))
        if checkpoint_rows:
            await conn.execute(insert(compactions), checkpoint_rows)
        if entry_rows:
            keys = [r["key"] for r in entry_rows]
            await conn.execute(delete(cache_entries).where(cache_entries.c.key.in_(keys)))
            await conn.execute(insert(cache_entries), entry_rows)
        if old := [{"of": r.app, "name": r.id} for r in changed] + [
            {"of": app, "name": name} for app, name in gone
        ]:
            await conn.execute(
                delete(prompt_roles).where(
                    prompt_roles.c.app == bindparam("of"), prompt_roles.c.role == bindparam("name")
                ),
                old,
            )
        if role_rows:
            await conn.execute(insert(prompt_roles), role_rows)
        if small:
            await conn.execute(delete(gateway_state).where(gateway_state.c.name.in_(list(small))))
            await conn.execute(
                insert(gateway_state),
                [{"name": n, "value_json": v, "updated_at": now} for n, v in small.items()],
            )
        await conn.execute(delete(sessions).where(sessions.c.last_seen_at < oldest_session))
        await conn.execute(
            delete(compactions).where(compactions.c.session_key.not_in(select(sessions.c.key)))
        )
        for kind, ttl in (("exact", gw.exact_cache.ttl_s), ("semantic", gw.semantic_cache.ttl_s)):
            await conn.execute(
                delete(cache_entries).where(
                    cache_entries.c.kind == kind,
                    cache_entries.c.created_at < _iso(clocks.wall - ttl),
                )
            )
    gw.saved_state.update(small)


async def load_state(gw: Gateway) -> None:
    """Read back what an earlier run saved, leaving out whatever has outlived its lifetime."""
    clocks = Clocks(gw)
    async with gw.db.connect() as conn:
        rows = (
            await conn.execute(
                select(sessions)
                .order_by(sessions.c.last_seen_at.desc())
                .limit(gw.sessions.max_sessions)
            )
        ).mappings()
        for row in reversed(list(rows)):
            session = session_of(row, clocks)
            if clocks.mono - session.last_seen <= gw.sessions.ttl_s(session.key):
                gw.sessions.restore(session)
        rows = (
            await conn.execute(
                select(compactions)
                .where(compactions.c.prompt_version == PROMPT_VERSION)
                .order_by(compactions.c.session_key, compactions.c.span_start)
            )
        ).mappings()
        by_session: dict[str, list[Checkpoint]] = {}
        for row in rows:
            if gw.sessions.peek(row["session_key"]) is not None:
                by_session.setdefault(row["session_key"], []).append(
                    Checkpoint(row["span_start"], row["span_end"], row["summary"], row["span_hash"])
                )
        for key, checkpoints in by_session.items():
            gw.compactions.by_session[key] = checkpoints
        rows = (
            await conn.execute(select(cache_entries).order_by(cache_entries.c.created_at))
        ).mappings()
        for row in rows:
            created = clocks.to_mono(_epoch(row["created_at"]))
            response = CanonicalResponse.model_validate(decompress(row["response"]))
            if row["kind"] == "exact":
                if clocks.mono - created <= gw.exact_cache.ttl_s:
                    gw.exact_cache.restore(row["key"], response, created)
            elif clocks.mono - created <= gw.semantic_cache.ttl_s:
                vector = np.frombuffer(row["vector"], dtype=np.float32).copy()
                entry = SemanticEntry(row["request_id"], row["text"], vector, response, created)
                gw.semantic_cache.restore(row["scope"], entry)
        rows = (await conn.execute(select(prompt_roles))).mappings()
        gw.recognizer.restore([role_of_row(row) for row in rows])
        rows = (await conn.execute(select(gateway_state))).mappings()
        for row in rows:
            _restore_small(gw, row["name"], json.loads(row["value_json"]))
            gw.saved_state[row["name"]] = row["value_json"]
