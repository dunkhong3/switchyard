"""Guards for the semantic cache, which refuse a hit whenever two questions differ in what matters (design section 9.6).

Two questions such as the price of one ticker today and the price of
another embed almost identically, so a hit also needs the same numbers,
dates, tickers, capitalized names, links and quoted strings, the same
negation words, and a similar length.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

NUMBER = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)*")
DATE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? \d{1,2}\b",
    re.IGNORECASE,
)
TICKER = re.compile(r"\$?\b[A-Z]{1,5}\b")
ENTITY = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")
URL = re.compile(r"https?://\S+")
QUOTED = re.compile(r"\"[^\"]+\"|'[^']+'")
NEGATIONS = frozenset(
    {"not", "no", "never", "without", "none", "nor", "neither", "cannot", "nobody", "nothing"}
)
LENGTH_RATIO = (0.8, 1.25)
OPENERS = frozenset(
    [
        "what",
        "who",
        "when",
        "where",
        "why",
        "how",
        "which",
        "is",
        "are",
        "was",
        "were",
        "do",
        "does",
        "did",
        "can",
        "could",
        "would",
        "should",
        "will",
        "please",
        "the",
        "a",
        "an",
        "tell",
        "give",
        "show",
        "explain",
        "list",
        "write",
        "summarize",
        "convert",
        "find",
        "compare",
        "describe",
        "translate",
        "i",
        "my",
        "we",
        "our",
        "it",
        "this",
        "that",
        "there",
    ]
)


@dataclass(frozen=True)
class Signature:
    numbers: frozenset[str]
    dates: frozenset[str]
    tickers: frozenset[str]
    entities: frozenset[str]
    urls: frozenset[str]
    quotes: frozenset[str]
    negations: frozenset[str]
    length: int


def signature(text: str) -> Signature:
    words = re.findall(r"[a-z']+", text.lower())
    negations = {w for w in words if w in NEGATIONS or w.endswith("n't")}
    entities = set(ENTITY.findall(text))
    # A capitalized word that starts a sentence names nothing when it is a
    # common opener, while a name such as 'Paris' at the start still counts.
    for opener in re.findall(r"(?:^|[.?!]\s+)([A-Z][a-z]+)", text):
        if opener.lower() in OPENERS:
            entities.discard(opener)
    return Signature(
        numbers=frozenset(n.replace(",", "") for n in NUMBER.findall(text)),
        dates=frozenset(d.lower() for d in DATE.findall(text)),
        tickers=frozenset(t.lstrip("$") for t in TICKER.findall(text) if len(t.lstrip("$")) > 1),
        entities=frozenset(entities),
        urls=frozenset(URL.findall(text)),
        quotes=frozenset(QUOTED.findall(text)),
        negations=frozenset(negations),
        length=len(text),
    )


def compare(a: str, b: str) -> str | None:
    """The first guard two texts fail, or None when every guard passes."""
    sa, sb = signature(a), signature(b)
    for name in ("numbers", "dates", "tickers", "entities", "urls", "quotes", "negations"):
        if getattr(sa, name) != getattr(sb, name):
            return name
    ratio = sa.length / max(sb.length, 1)
    if not LENGTH_RATIO[0] <= ratio <= LENGTH_RATIO[1]:
        return "length"
    return None
