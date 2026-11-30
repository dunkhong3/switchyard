"""ULIDs, which are sortable unique IDs made of a millisecond timestamp and 80 random bits.

Request IDs sort by time, which keeps ledger scans cheap. The randomness comes
from an injected generator, so tests get the same IDs on every run, while the
gateway uses `secure_ids`, which draws from the operating system.
"""

from __future__ import annotations

import random
import secrets
from dataclasses import dataclass, field

from switchyard.core.clock import Clock

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def encode_ulid(timestamp_ms: int, randomness: int) -> str:
    """Encode a 48-bit timestamp and 80 bits of randomness as 26 Crockford base32 characters."""
    if not 0 <= timestamp_ms < (1 << 48):
        raise ValueError("timestamp out of range for a ULID")
    if not 0 <= randomness < (1 << 80):
        raise ValueError("randomness out of range for a ULID")
    value = (timestamp_ms << 80) | randomness
    chars = [_CROCKFORD[(value >> shift) & 31] for shift in range(125, -1, -5)]
    return "".join(chars)


def decode_ulid_time_ms(ulid: str) -> int:
    """Return the millisecond timestamp a ULID was made at."""
    value = 0
    for ch in ulid.upper():
        value = (value << 5) | _CROCKFORD.index(ch)
    return value >> 80


def is_ulid(text: str) -> bool:
    return len(text) == 26 and all(c in _CROCKFORD for c in text.upper()) and text[0] <= "7"


@dataclass
class IdGenerator:
    """Makes ULIDs from an injected clock and generator, strictly increasing within a process."""

    clock: Clock
    rng: random.Random = field(default_factory=lambda: secrets.SystemRandom())
    _last: str = ""

    def new(self) -> str:
        ms = int(self.clock.now().timestamp() * 1000)
        candidate = encode_ulid(ms, self.rng.getrandbits(80))
        if candidate <= self._last:
            # Two IDs in the same millisecond, or a clock that stepped back, so
            # we bump the previous one, which keeps IDs unique and sorted.
            last_ms = decode_ulid_time_ms(self._last)
            last_rand = _random_part(self._last)
            candidate = encode_ulid(last_ms, (last_rand + 1) % (1 << 80))
        self._last = candidate
        return candidate


def _random_part(ulid: str) -> int:
    value = 0
    for ch in ulid.upper():
        value = (value << 5) | _CROCKFORD.index(ch)
    return value & ((1 << 80) - 1)


def secure_ids(clock: Clock) -> IdGenerator:
    """Return the generator the gateway uses, backed by the operating system's randomness."""
    return IdGenerator(clock=clock, rng=secrets.SystemRandom())
