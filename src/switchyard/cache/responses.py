"""The exact and semantic response caches (design section 9.6).

The exact cache answers a request that is the same, word for word and
parameter for parameter, as one answered recently, and only requests whose
answer is meant to be repeatable, at temperature 0 or with a seed. The
semantic cache, which an app must turn on, also answers a question phrased
a little differently, but only a first-turn question without tools, only
within the same app, prompt family, parameters and earlier context, only
above a high similarity, and only when every guard agrees. Both keep their
entries in memory with a lifetime and a size cap, and remember the entries
of apps that store full content, so the gateway can write those to the
`cache_entries` table and read them back after a restart.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt

from switchyard.cache.guards import compare
from switchyard.core.types import CanonicalRequest, CanonicalResponse

Mode = Literal["default", "off", "exact", "semantic"]


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def params_hash(req: CanonicalRequest) -> str:
    params = req.params.model_dump(mode="json", exclude={"max_tokens_field", "stop_was_string"})
    return hashlib.sha256(_json(params).encode()).hexdigest()[:16]


def exact_key(req: CanonicalRequest, policy: str) -> str:
    payload = _json(
        [
            req.app,
            req.requested_model,
            policy,
            [b.model_dump(mode="json") for b in req.system],
            [m.model_dump(mode="json") for m in req.messages],
            [t.model_dump(mode="json") for t in req.tools],
            params_hash(req),
        ]
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def repeatable(req: CanonicalRequest) -> bool:
    return req.params.temperature == 0 or req.params.seed is not None


@dataclass
class ExactCache:
    ttl_s: float = 86_400.0
    max_entries: int = 10_000
    _items: OrderedDict[str, tuple[float, CanonicalResponse]] = field(
        default_factory=lambda: OrderedDict[str, tuple[float, CanonicalResponse]]()
    )
    hits: int = 0
    # The app of each new entry that may be kept on disk, by key, until the gateway saves it.
    unsaved: dict[str, str] = field(default_factory=lambda: dict[str, str]())

    def get(self, key: str, now: float) -> CanonicalResponse | None:
        found = self._items.get(key)
        if found is None or now - found[0] > self.ttl_s:
            return None
        self._items.move_to_end(key)
        self.hits += 1
        return found[1]

    def put(
        self, key: str, response: CanonicalResponse, now: float, *, app: str | None = None
    ) -> None:
        """Keep an answer, and with `app`, which names an app that stores full content, keep
        it on disk too."""
        self.restore(key, response, now)
        if app is not None:
            self.unsaved[key] = app

    def restore(self, key: str, response: CanonicalResponse, created: float) -> None:
        self._items[key] = (created, response)
        self._items.move_to_end(key)
        while len(self._items) > self.max_entries:
            self._items.popitem(last=False)

    def entry(self, key: str) -> tuple[float, CanonicalResponse] | None:
        """An entry and when it was made, without counting as a use."""
        return self._items.get(key)


@dataclass(frozen=True)
class SemanticEntry:
    request_id: str
    text: str
    vector: npt.NDArray[np.float32]
    response: CanonicalResponse
    created: float


@dataclass(frozen=True)
class SemanticHit:
    entry: SemanticEntry
    similarity: float


def semantic_scope(req: CanonicalRequest, family: str) -> str | None:
    """The scope a question may be answered within, or None when it is not eligible at all.

    It must be a first-turn question without tools, and everything before the
    last user message is part of the scope, so earlier context is identical.
    """
    if req.tools or not req.messages or req.messages[-1].role != "user":
        return None
    earlier = [m.model_dump(mode="json") for m in req.messages[:-1]]
    system = [b.model_dump(mode="json") for b in req.system]
    payload = _json([req.app, req.requested_model, family, params_hash(req), system, earlier])
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass
class SemanticCache:
    threshold: float = 0.97
    ttl_s: float = 21_600.0
    per_scope: int = 1_000
    _scopes: dict[str, list[SemanticEntry]] = field(
        default_factory=lambda: dict[str, list[SemanticEntry]]()
    )
    refusals: dict[str, int] = field(default_factory=lambda: dict[str, int]())
    # New entries that may be kept on disk, with their scope and app, until the gateway saves them.
    unsaved: list[tuple[str, SemanticEntry, str]] = field(
        default_factory=lambda: list[tuple[str, SemanticEntry, str]]()
    )

    def lookup(
        self, scope: str, text: str, vector: npt.NDArray[np.float32], now: float
    ) -> SemanticHit | None:
        best: SemanticHit | None = None
        for entry in self._scopes.get(scope, []):
            if now - entry.created > self.ttl_s:
                continue
            similarity = float(entry.vector @ vector)
            if similarity < self.threshold or (best is not None and similarity <= best.similarity):
                continue
            failed = compare(text, entry.text)
            if failed is not None:
                self.refusals[failed] = self.refusals.get(failed, 0) + 1
                continue
            best = SemanticHit(entry, similarity)
        return best

    def put(self, scope: str, entry: SemanticEntry, *, app: str | None = None) -> None:
        """Keep an entry, and with `app`, which names an app that stores full content, keep
        it on disk too."""
        self.restore(scope, entry)
        if app is not None:
            self.unsaved.append((scope, entry, app))

    def restore(self, scope: str, entry: SemanticEntry) -> None:
        entries = self._scopes.setdefault(scope, [])
        entries.append(entry)
        del entries[: max(0, len(entries) - self.per_scope)]
