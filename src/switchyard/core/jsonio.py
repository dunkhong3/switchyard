"""Compact JSON as bytes, from the standard library (ADR 0030).

The gateway encodes request bodies and stream events and parses upstream
responses through these two functions, which write the same compact UTF-8
JSON that orjson did, until four memory-safety advisories against its latest
release, with no fix, made us drop it. A value that is not a finite number is
refused both ways, as orjson refused it when parsing and as the JSON standard
does, rather than written or read as `NaN` or `Infinity`, and `loads` reads
bytes or text.
"""

from __future__ import annotations

import json
from typing import Any


def dumps(obj: Any) -> bytes:
    """`obj` as compact JSON in UTF-8 bytes."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _refuse(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


def loads(data: bytes | str) -> Any:
    """Parse JSON from bytes or text, raising `ValueError` when it is not valid JSON or UTF-8."""
    return json.loads(data, parse_constant=_refuse)
