"""Rubrics for the LLM judge and the parsers of its replies (design sections 14.5 and 14.8).

The offline evals and the gateway's online audits judge with the same
versioned rubric files, so a grade means the same thing in both, and the
rubric's name is part of every judgement's record. A reply that holds no
verdict in the expected form gives None, never a guess.
"""

from __future__ import annotations

import re
from pathlib import Path

RUBRICS = Path(__file__).parent / "rubrics"


def rubric(name: str) -> str:
    return (RUBRICS / f"{name}.md").read_text()


def verdict(text: str) -> str | None:
    """A pairwise verdict, which is 'A', 'B' or 'TIE', from the last one the reply names."""
    found = re.findall(r"\[\[(A|B|TIE)\]\]", text.upper())
    if found:
        return found[-1]
    bare = text.strip().upper()
    return bare if bare in ("A", "B", "TIE") else None


def grade(text: str) -> int | None:
    """A single answer's grade from 1 to 10, from the last one the reply names in double brackets."""
    found = re.findall(r"\[\[(\d{1,2})\]\]", text)
    if not found:
        return None
    value = int(found[-1])
    return value if 1 <= value <= 10 else None
