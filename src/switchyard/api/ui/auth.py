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
address, and a session ends at logout or after its lifetime. Sessions live
in memory, so a restart logs everyone out.
"""

from __future__ import annotations

import hmac
import secrets
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

SESSION_COOKIE = "sy_session"
LOGIN_COOKIE = "sy_login"


@dataclass
class UiSession:
    token: str
    key_id: str
    csrf: str
    expires: float


def same(presented: str | None, expected: str) -> bool:
    """Whether a presented token is the expected one, compared in constant time."""
    return presented is not None and hmac.compare_digest(presented.encode(), expected.encode())


@dataclass
class UiAuth:
    lifetime_s: float = 8 * 3600.0
    max_failures: int = 5
    window_s: float = 300.0
    clock: Callable[[], float] = time.monotonic
    _sessions: dict[str, UiSession] = field(default_factory=lambda: dict[str, UiSession]())
    _failures: dict[str, deque[float]] = field(default_factory=lambda: dict[str, deque[float]]())

    def create(self, key_id: str) -> UiSession:
        session = UiSession(
            token=secrets.token_urlsafe(32),
            key_id=key_id,
            csrf=secrets.token_urlsafe(32),
            expires=self.clock() + self.lifetime_s,
        )
        self._sessions[session.token] = session
        return session

    def get(self, token: str | None) -> UiSession | None:
        if not token:
            return None
        session = self._sessions.get(token)
        if session is None:
            return None
        if session.expires <= self.clock():
            del self._sessions[token]
            return None
        return session

    def end(self, token: str | None) -> None:
        if token:
            self._sessions.pop(token, None)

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
