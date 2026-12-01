"""Choosing among replicas of one model by expected prefix-cache hits and queue delay (design section 10.6).

When several local backends serve the same model, which is what two GPUs
that each run a copy look like, the gateway puts them in order of
w_prefix x expected prefix-hit tokens - w_load x predicted queue delay, and
a tie goes to the less loaded one. The expected hits come from a small index
per backend of the prompts recently sent there. It holds each prompt's
rolling hash at every message boundary, which are the same hashes sessions
keep (`context/sessions.py`), in an LRU, which is a store that forgets the
least recently used entry first, sized at 50,000 blocks of 16 tokens. A
backend whose KV cache, which is the memory holding the keys and values of
past tokens, is nearly full evicts cached prefixes sooner, so its index
shrinks to the free share of that cache. The default w_prefix is the prefill
time that one cached token saves, which puts both terms in milliseconds.
This is a single-host version of llm-d's prefix-cache scorer, and with one
backend per model it changes nothing.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field

BLOCK_TOKENS = 16
INDEX_BLOCKS = 50_000
MIN_INDEX_BLOCKS = 1_000


@dataclass
class PrefixIndex:
    """Prefix hashes recently sent to one backend, each weighted by the blocks it adds."""

    capacity_blocks: int = INDEX_BLOCKS
    entries: OrderedDict[str, int] = field(default_factory=lambda: OrderedDict[str, int]())
    size_blocks: int = 0

    def hit_tokens(self, hashes: Sequence[str], tokens: Sequence[int]) -> int:
        """Tokens up to the longest boundary of this prompt that the backend has seen."""
        for digest, count in reversed(list(zip(hashes, tokens, strict=True))):
            if digest in self.entries:
                return count
        return 0

    def record(self, hashes: Sequence[str], tokens: Sequence[int], kv_usage: float = 0.0) -> None:
        """Remember a prompt sent here, longest prefix first so that the shorter, shared ones
        are the most recently used and outlive it, as they do in vLLM's block cache."""
        added = [
            (digest, max(1, math.ceil((count - before) / BLOCK_TOKENS)))
            for digest, count, before in zip(hashes, tokens, [0, *tokens[:-1]], strict=True)
        ]
        for digest, blocks in reversed(added):
            if digest in self.entries:
                self.entries.move_to_end(digest)
                continue
            self.entries[digest] = blocks
            self.size_blocks += blocks
        free = 1.0 - min(max(kv_usage, 0.0), 1.0)
        limit = max(MIN_INDEX_BLOCKS, int(self.capacity_blocks * free))
        while self.size_blocks > limit and self.entries:
            _, blocks = self.entries.popitem(last=False)
            self.size_blocks -= blocks


@dataclass(frozen=True)
class Replica:
    """One backend of a model as replica scoring sees it."""

    provider_id: str
    hit_tokens: int
    queue_ms: float
    load: int


def score(replica: Replica, *, w_prefix: float, w_load: float) -> float:
    return w_prefix * replica.hit_tokens - w_load * replica.queue_ms


def order(replicas: Sequence[Replica], *, w_prefix: float, w_load: float) -> list[Replica]:
    """Best score first, then least loaded, then config order, which the stable sort keeps."""
    return sorted(replicas, key=lambda r: (-score(r, w_prefix=w_prefix, w_load=w_load), r.load))
