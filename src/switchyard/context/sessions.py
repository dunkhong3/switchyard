"""Session state, which is what makes routing aware of prompt caches (design sections 7.8 and 9.5).

A session remembers, for each model, the rolling hashes of what it last
sent there at each message boundary, so the router can tell how much of a
new request's prefix that model has probably cached. That share depends on
how long ago it was sent, and the hit model learns it per provider kind in
age buckets from what providers really report as cached, starting from
each cache's known lifetime. Sessions live in memory in an LRU of 10,000,
and derived sessions expire sooner than ones the client named. The store
remembers which sessions changed, so the gateway can write just those to the
`sessions` table every few seconds and read them back when it starts, and a
restart keeps what each model has probably cached.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict, deque
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

from switchyard.context.tokenizers import HeuristicCounter
from switchyard.core.types import CanonicalRequest

AGE_BUCKETS_S = (60.0, 300.0, 900.0, 3600.0, math.inf)
MIN_OBSERVATIONS = 5
RATE_WINDOW_S = 600.0
_COUNTER = HeuristicCounter()


def rolling_hashes(req: CanonicalRequest) -> tuple[list[str], list[int]]:
    """A hash and a running token count at every message boundary, the first covering system and tools."""
    head = json.dumps(
        [
            [b.model_dump(mode="json") for b in req.system],
            [t.model_dump(mode="json") for t in req.tools],
        ],
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(head.encode()).hexdigest()
    hashes, tokens = [digest], [_COUNTER.count_text(head)]
    for message in req.messages:
        body = json.dumps(message.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256((digest + body).encode()).hexdigest()
        hashes.append(digest)
        tokens.append(tokens[-1] + _COUNTER.count_text(body))
    return hashes, tokens


def common_prefix(a: Sequence[str], b: Sequence[str]) -> int:
    """How many leading boundaries two hash lists share."""
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


@dataclass(frozen=True)
class Draw:
    """What exploration drew at a session's first request, which holds for the whole session.

    With a chance of `epsilon` the session goes to a model from the pool, each
    of which is as likely as the others, and otherwise it follows its policy.
    `model` is the one it went to, or None (design section 7.9).
    """

    epsilon: float
    pool: tuple[str, ...]
    model: str | None = None

    def among(self, able: Collection[str]) -> Draw:
        """The draw once a request has come that only the `able` models can take, because a
        session leaves the model it tried for good when that model cannot take a request, and
        its policy serves it from there on, so that model's share of the chance goes there too."""
        pool = tuple(m for m in self.pool if m in able)
        if pool == self.pool:
            return self
        left = self.epsilon * len(pool) / len(self.pool)
        return Draw(left, pool, self.model if self.model in pool else None)

    def chance(self, model: str, policy_pick: str) -> float:
        """The chance that a session's one draw leads a request of it to `model`, when a session
        that follows its policy would send the request to `policy_pick`."""
        tried = self.epsilon / len(self.pool) if model in self.pool else 0.0
        return tried + (1.0 - self.epsilon) * (model == policy_pick)


@dataclass
class ModelPrefix:
    sent_at: float
    hashes: list[str]
    tokens: list[int]


@dataclass
class Session:
    key: str
    app: str
    created: float
    last_seen: float
    turns: int = 0
    current_model: str | None = None
    current_family: str | None = None
    models: dict[str, ModelPrefix] = field(default_factory=lambda: dict[str, ModelPrefix]())
    times: deque[float] = field(default_factory=lambda: deque[float](maxlen=64))
    # The strong model the session moved to, the turn it moved at and why, which its lease
    # holds it to (design section 7.11), and the trouble counted when it last moved or its
    # hold ended, so a later escalation needs trouble of its own.
    escalated_to: str | None = None
    escalated_at: int | None = None
    escalation_reasons: list[str] = field(default_factory=lambda: list[str]())
    trouble_baseline: dict[str, int] = field(default_factory=lambda: dict[str, int]())
    # Requests that repeated the one before them or that the gateway had to retry, and the
    # last request's ID and digest, which tell a repeat from the same request routed again.
    retries: int = 0
    last_request_id: str | None = None
    last_digest: str | None = None
    # What exploration drew at the first request, or None when it drew nothing.
    draw: Draw | None = None
    # The role of each prompt that the session has sent, by the hash of the prompt (ADR 0056).
    roles: dict[str, str] = field(default_factory=lambda: dict[str, str]())

    def rate_per_minute(self, now: float) -> float:
        recent = [t for t in self.times if now - t <= RATE_WINDOW_S]
        if len(recent) < 2:
            return 0.0
        span = max(now - recent[0], 1.0)
        return 60.0 * (len(recent) - 1) / span

    def prefix_tokens(self, model: str, hashes: Sequence[str]) -> tuple[int, float | None]:
        """The tokens of the longest prefix last sent to a model, and when it was sent."""
        sent = self.models.get(model)
        if sent is None:
            return 0, None
        shared = common_prefix(sent.hashes, hashes)
        return (sent.tokens[shared - 1] if shared else 0), sent.sent_at


@dataclass
class SessionStore:
    max_sessions: int = 10_000
    implicit_ttl_s: float = 1_800.0
    explicit_ttl_s: float = 86_400.0
    _sessions: OrderedDict[str, Session] = field(
        default_factory=lambda: OrderedDict[str, Session]()
    )
    # The keys of sessions that changed since the gateway last saved them.
    dirty: set[str] = field(default_factory=lambda: set[str]())

    def get(self, key: str, app: str, now: float, *, explicit: bool) -> Session:
        ttl = self.explicit_ttl_s if explicit else self.implicit_ttl_s
        found = self._sessions.get(key)
        if found is None or now - found.last_seen > ttl:
            found = Session(key=key, app=app, created=now, last_seen=now)
            self._sessions[key] = found
        self._sessions.move_to_end(key)
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)
        return found

    def changed(self, key: str) -> None:
        self.dirty.add(key)

    def peek(self, key: str) -> Session | None:
        """A session by key, without counting as a use."""
        return self._sessions.get(key)

    def restore(self, session: Session) -> None:
        """Put back a session saved before a restart, as the most recently used."""
        self._sessions[session.key] = session
        self._sessions.move_to_end(session.key)
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)

    def ttl_s(self, key: str) -> float:
        """How long a session lives idle, which is longer for one the client named."""
        return self.implicit_ttl_s if key.startswith("d:") else self.explicit_ttl_s

    def named(self, session_id: str) -> list[Session]:
        """The live sessions a client named `session_id`, one for each app and lease it used."""
        out: list[Session] = []
        for key, session in self._sessions.items():
            parts = key.split(":")
            if len(parts) == 4 and parts[0] == "s" and parts[2] == session_id:
                out.append(session)
        return out

    def __len__(self) -> int:
        return len(self._sessions)


def bucket(age_s: float) -> int:
    return next(i for i, limit in enumerate(AGE_BUCKETS_S) if age_s <= limit)


@dataclass
class HitModel:
    """The chance a sent prefix is still cached, per provider kind and age bucket, learned from usage."""

    seen: dict[tuple[str, int], tuple[float, int]] = field(
        default_factory=lambda: dict[tuple[str, int], tuple[float, int]]()
    )

    def p_hit(self, kind: str, age_s: float, ttl_s: float | None) -> float:
        found = self.seen.get((kind, bucket(age_s)))
        if found is not None and found[1] >= MIN_OBSERVATIONS:
            return found[0] / found[1]
        if ttl_s is not None:
            # An explicit lifetime is close to all or nothing.
            return 1.0 if age_s < ttl_s else 0.0
        # Automatic and local prefix caches fade with load, so start from a guess.
        return 0.8 if age_s < 600 else 0.3

    def observe(self, kind: str, age_s: float, expected_tokens: int, cached_tokens: int) -> None:
        if expected_tokens <= 0:
            return
        share = min(1.0, max(0.0, cached_tokens / expected_tokens))
        key = (kind, bucket(age_s))
        total, n = self.seen.get(key, (0.0, 0))
        self.seen[key] = (total + share, n + 1)
