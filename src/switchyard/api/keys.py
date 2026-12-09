"""Client keys, stored only as HMAC-SHA256(pepper, key) (design section 5.5).

A key is `syk_` followed by 43 base64url characters, which is 256 random
bits. The gateway keeps every live key's hash in memory, so a request does
not wait on the database, and it reloads that cache every five seconds, so a
key that the CLI revokes while the server runs stops working within that
time, because the CLI is another process that only updates the database. It
also reloads at most once a second when it sees an unknown key, which picks
up keys the CLI makes without letting bad keys turn into database reads.
"""

from __future__ import annotations

import fnmatch
import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass, field

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncEngine

from switchyard.core.clock import Clock, utc_iso
from switchyard.core.errors import ConfigError
from switchyard.core.ids import IdGenerator
from switchyard.telemetry.ledger.schema import api_keys

KEY_PREFIX = "syk_"
# The longest a key revoked by another process, such as `switchyard keys revoke`, keeps working.
REFRESH_S = 5.0
ALL_SCOPES = ("chat", "feedback", "leases", "admin")


def generate_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_key(key: str, pepper: str) -> str:
    if not pepper:
        raise ConfigError(
            "SWITCHYARD_KEY_PEPPER is not set, so keys cannot be hashed",
            key="SWITCHYARD_KEY_PEPPER",
        )
    return hmac.new(pepper.encode(), key.encode(), hashlib.sha256).hexdigest()


@dataclass(frozen=True)
class KeyRecord:
    id: str
    name: str
    key_hash: str
    default_app: str
    allowed_apps: tuple[str, ...] = ()
    allowed_models: tuple[str, ...] = ("*",)
    budget_ids: tuple[str, ...] = ()
    scopes: tuple[str, ...] = ("chat", "feedback", "leases")
    created_at: str = ""
    revoked_at: str | None = None

    def may_use_app(self, app: str) -> bool:
        return app == self.default_app or app in self.allowed_apps or "*" in self.allowed_apps

    def may_use_model(self, model: str) -> bool:
        return any(fnmatch.fnmatchcase(model, pattern) for pattern in self.allowed_models)

    def has_scope(self, scope: str) -> bool:
        return scope in self.scopes


@dataclass
class KeyStore:
    engine: AsyncEngine
    pepper: str
    clock: Clock
    ids: IdGenerator
    _by_hash: dict[str, KeyRecord] = field(default_factory=lambda: dict[str, KeyRecord]())
    _last_refresh: float = -1e9
    _loading: bool = False

    async def load(self) -> None:
        async with self.engine.connect() as conn:
            rows = (
                (await conn.execute(select(api_keys).where(api_keys.c.revoked_at.is_(None))))
                .mappings()
                .all()
            )
        self._by_hash = {row["key_hash"]: _record(dict(row)) for row in rows}
        self._last_refresh = self.clock.monotonic()

    async def verify(self, presented: str) -> KeyRecord | None:
        if not presented.startswith(KEY_PREFIX):
            return None
        digest = hash_key(presented, self.pepper)
        if self.clock.monotonic() - self._last_refresh >= REFRESH_S:
            await self._refresh()
        record = self._by_hash.get(digest)
        if record is None and self.clock.monotonic() - self._last_refresh >= 1.0:
            await self._refresh()
            record = self._by_hash.get(digest)
        if (
            record is not None
            and hmac.compare_digest(record.key_hash, digest)
            and record.revoked_at is None
        ):
            return record
        return None

    def active(self, key_id: str) -> bool:
        """Whether a key is known and not revoked, as of the last reload of the cache."""
        return any(r.id == key_id for r in self._by_hash.values())

    async def _refresh(self) -> None:
        """Reload the cache, unless another request is reloading it, which then uses the old one."""
        if self._loading:
            return
        self._loading = True
        try:
            await self.load()
        finally:
            self._loading = False

    async def create(
        self,
        name: str,
        *,
        default_app: str = "default",
        allowed_apps: tuple[str, ...] = (),
        allowed_models: tuple[str, ...] = ("*",),
        budget_ids: tuple[str, ...] = (),
        scopes: tuple[str, ...] = ("chat", "feedback", "leases"),
    ) -> tuple[str, KeyRecord]:
        unknown = [s for s in scopes if s not in ALL_SCOPES]
        if unknown:
            raise ValueError(f"unknown scopes {unknown}; known: {', '.join(ALL_SCOPES)}")
        key = generate_key()
        record = KeyRecord(
            id="key_" + self.ids.new(),
            name=name,
            key_hash=hash_key(key, self.pepper),
            default_app=default_app,
            allowed_apps=allowed_apps,
            allowed_models=allowed_models,
            budget_ids=budget_ids,
            scopes=scopes,
            created_at=utc_iso(self.clock.now()),
        )
        async with self.engine.begin() as conn:
            await conn.execute(api_keys.insert().values(**_row(record)))
        self._by_hash[record.key_hash] = record
        return key, record

    async def revoke(self, key_id: str) -> bool:
        async with self.engine.begin() as conn:
            result = await conn.execute(
                update(api_keys)
                .where(api_keys.c.id == key_id, api_keys.c.revoked_at.is_(None))
                .values(revoked_at=utc_iso(self.clock.now()))
            )
        self._by_hash = {h: r for h, r in self._by_hash.items() if r.id != key_id}
        return (result.rowcount or 0) > 0

    async def list(self) -> list[KeyRecord]:
        async with self.engine.connect() as conn:
            rows = (
                (await conn.execute(select(api_keys).order_by(api_keys.c.created_at)))
                .mappings()
                .all()
            )
        return [_record(dict(row)) for row in rows]


def _row(record: KeyRecord) -> dict[str, object]:
    return {
        "id": record.id,
        "name": record.name,
        "key_hash": record.key_hash,
        "default_app": record.default_app,
        "allowed_apps_json": json.dumps(list(record.allowed_apps)),
        "allowed_models_json": json.dumps(list(record.allowed_models)),
        "budget_ids_json": json.dumps(list(record.budget_ids)),
        "scopes_json": json.dumps(list(record.scopes)),
        "created_at": record.created_at,
        "revoked_at": record.revoked_at,
    }


def _record(row: dict[str, object]) -> KeyRecord:
    return KeyRecord(
        id=str(row["id"]),
        name=str(row["name"]),
        key_hash=str(row["key_hash"]),
        default_app=str(row["default_app"]),
        allowed_apps=tuple(json.loads(str(row["allowed_apps_json"]))),
        allowed_models=tuple(json.loads(str(row["allowed_models_json"]))),
        budget_ids=tuple(json.loads(str(row["budget_ids_json"]))),
        scopes=tuple(json.loads(str(row["scopes_json"]))),
        created_at=str(row["created_at"]),
        revoked_at=str(row["revoked_at"]) if row.get("revoked_at") else None,
    )
