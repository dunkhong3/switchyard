"""Seeded random number generators, so every random choice can be replayed.

Logic never touches the global `random` module. A component receives a
`random.Random` built here, and a routing decision gets one seeded from its
request ID and the global seed, which is what makes a replay reproduce the
same decision.
"""

from __future__ import annotations

import hashlib
import random


def make_rng(seed: int) -> random.Random:
    """Return an independent generator seeded with `seed`."""
    return random.Random(seed)


def derive_seed(*parts: object) -> int:
    """Derive a 64-bit seed from any parts, stable across processes and platforms."""
    text = "\x1f".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def request_rng(request_id: str, global_seed: int) -> random.Random:
    """Return the generator for one request, seeded with hash(request ID, global seed)."""
    return random.Random(derive_seed(global_seed, request_id))


def stable_unit(*parts: object) -> float:
    """Map any parts to a number in [0, 1) that is the same on every run.

    Fake models use it to decide whether they answer an item correctly, and
    canary assignment uses it to split traffic, because both must agree
    between runs without sharing any state.
    """
    return derive_seed(*parts) / float(1 << 64)
