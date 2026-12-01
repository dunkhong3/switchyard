"""Reading a tool call's arguments, which models sometimes write as broken JSON.

The router and the Anthropic translator both need to know whether earlier
tool arguments can be turned into the JSON object that Anthropic requires,
so they share this one reading of them and cannot disagree (design sections
6.3 and 7.4).
"""

from __future__ import annotations

import json
from typing import Any, cast

import json_repair


def read_tool_arguments(raw: str) -> tuple[dict[str, Any] | None, bool]:
    """The arguments as an object and whether they needed repair, or None when no object can be made of them."""
    if not raw.strip():
        return {}, False
    try:
        value: Any = json.loads(raw)
    except json.JSONDecodeError:
        repaired: Any = json_repair.loads(raw)
        if isinstance(repaired, dict):
            return cast(dict[str, Any], repaired), True
        return None, False
    if isinstance(value, dict):
        return cast(dict[str, Any], value), False
    return None, False
