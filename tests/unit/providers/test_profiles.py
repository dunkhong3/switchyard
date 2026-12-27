"""Provider profiles hold only quirks that the gateway acts on (M39, design section 6.6)."""

from __future__ import annotations

import re
from dataclasses import fields
from pathlib import Path

from switchyard.providers.profiles import Profile

SRC = Path(__file__).resolve().parents[3] / "src" / "switchyard"


def test_something_reads_every_field_of_a_profile() -> None:
    # Regression: the profile of OpenRouter named the field that holds a call's cost, which the
    # design said we kept, and no code had ever read it.
    code = "\n".join(p.read_text() for p in SRC.rglob("*.py") if p.name != "profiles.py")
    unread = [f.name for f in fields(Profile) if not re.search(rf"\bprofile\.{f.name}\b", code)]
    assert unread == []
