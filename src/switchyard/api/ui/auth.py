"""Logging in to the admin pages, and the CSRF token that every form carries (design section 13.6).

Login takes a key with the admin scope, checks it the way the API does, and
keeps a session in memory whose random token goes into an HttpOnly,
SameSite=Strict cookie, which means a page's scripts cannot read it and a
browser never sends it with a request that another site started. Each
session also has a CSRF token, which is a random value that every form posts
back and the server compares in constant time, so a form on another site
cannot act as the admin even in a browser that ignores SameSite. The login
form, which comes before any session, carries a token of its own that must
match a short-lived cookie. Failed logins are limited for each client
address, and a session ends at logout, after its lifetime or once its key is
revoked. Sessions live in memory and in the `ui_sessions` table, which keeps
a SHA-256 hash of each token rather than the token, so a restart keeps
everyone logged in while their sessions last.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from sqlalchemy import delete, insert, select
from sqlalchemy.ext.asyncio import AsyncEngine

from switchyard.core.clock import utc_iso
from switchyard.telemetry.ledger.schema import ui_sessions

SESSION_COOKIE = "sy_session"
LOGIN_COOKIE = "sy_login"


@dataclass
class UiSession:
    # Empty for a session read back after a restart, whose token only the browser holds.
    token: str
    key_id: str
    csrf: str
    # Wall time in seconds since the epoch, which means the same after a restart.
    expires: float


def token_hash(token: str) -> str:
    """What the store keeps of a token, which is enough to find a session and not to forge one."""
    return hashlib.sha256(token.encode()).hexdigest()


def _iso(wall: float) -> str:
    return utc_iso(datetime.fromtimestamp(wall, UTC))


def same(presented: str | None, expected: str) -> bool:
    """Whether a presented token is the expected one, compared in constant time."""
    return presented is not None and hmac.compare_digest(presented.encode(), expected.encode())


@dataclass
class UiAuth:
    lifetime_s: float = 8 * 3600.0
    max_failures: int = 5
    window_s: float = 300.0
    clock: Callable[[], float] = time.time
    # The ledger database, where logins outlive a restart, or None to keep them in memory only.
    db: AsyncEngine | None = None
    # Sessions by the hash of their token.
    _sessions: dict[str, UiSession] = field(default_factory=lambda: dict[str, UiSession]())
    _failures: dict[str, deque[float]] = field(default_factory=lambda: dict[str, deque[float]]())

    def create(self, key_id: str) -> UiSession:
        session = UiSession(
            token=secrets.token_urlsafe(32),
            key_id=key_id,
            csrf=secrets.token_urlsafe(32),
            expires=self.clock() + self.lifetime_s,
        )
        self._sessions[token_hash(session.token)] = session
        return session

    def get(self, token: str | None) -> UiSession | None:
        if not token:
            return None
        key = token_hash(token)
        session = self._sessions.get(key)
        if session is None:
            return None
        if session.expires <= self.clock():
            del self._sessions[key]
            return None
        return session

    def end(self, token: str | None) -> None:
        if token:
            self._sessions.pop(token_hash(token), None)

    async def remember(self, session: UiSession) -> None:
        """Keep a new session on disk, dropping any that have expired."""
        if self.db is None:
            return
        async with self.db.begin() as conn:
            await conn.execute(
                delete(ui_sessions).where(ui_sessions.c.expires_at <= _iso(self.clock()))
            )
            await conn.execute(
                insert(ui_sessions).values(
                    token_hash=token_hash(session.token),
                    key_id=session.key_id,
                    csrf=session.csrf,
                    expires_at=_iso(session.expires),
                )
            )

    async def forget(self, token: str | None) -> None:
        if self.db is None or not token:
            return
        async with self.db.begin() as conn:
            await conn.execute(
                delete(ui_sessions).where(ui_sessions.c.token_hash == token_hash(token))
            )

    async def restore(self) -> None:
        """Read back the sessions that have not expired, which the app does when it starts."""
        if self.db is None:
            return
        now = self.clock()
        async with self.db.connect() as conn:
            rows = (await conn.execute(select(ui_sessions))).mappings().all()
        for row in rows:
            expires = datetime.fromisoformat(row["expires_at"]).timestamp()
            if expires > now:
                self._sessions[row["token_hash"]] = UiSession(
                    token="", key_id=row["key_id"], csrf=row["csrf"], expires=expires
                )

    def _recent(self, client: str) -> deque[float]:
        now = self.clock()
        failures = self._failures.setdefault(client, deque[float]())
        while failures and now - failures[0] > self.window_s:
            failures.popleft()
        return failures

    def may_try(self, client: str) -> bool:
        """Whether a client may try to log in, which it may not after too many recent failures."""
        return len(self._recent(client)) < self.max_failures

    def failed(self, client: str) -> None:
        self._recent(client).append(self.clock())

    def succeeded(self, client: str) -> None:
        self._failures.pop(client, None)
