"""The E10 pair set, questions that look alike but must never share a cached answer (design section 9.6).

Each pair starts from a template and changes exactly one thing that changes
the answer, which is a number, a ticker, a date, a name or a negation, so a
semantic cache that returned one pair member's answer for the other would
be wrong. Paraphrases that keep every such detail are generated too, as the
pairs a cache may serve.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

TEMPLATES = [
    ("What is the share price of {ticker} on {date}?", ("ticker", "date")),
    ("Convert {number} US dollars to euros.", ("number",)),
    ("How far is {city} from {city2} by train?", ("city",)),
    ("Does the {city} office {neg}support remote work?", ("neg",)),
    ("Summarize the quarterly report published on {date}.", ("date",)),
    ("What was {ticker} revenue growth in {year}?", ("ticker", "year")),
    ("Is {number} a prime number?", ("number",)),
    ("Should we {neg}renew the contract with {city} Logistics?", ("neg", "city")),
]
TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "META"]
CITIES = ["Paris", "Berlin", "Madrid", "Lisbon", "Vienna", "Prague"]
DATES = ["2026-03-31", "2026-06-30", "2026-09-30", "2026-12-31"]
PARAPHRASE = {
    "What is": "Tell me",
    "How far is": "What is the distance from",
    "Convert": "Please convert",
}


@dataclass(frozen=True)
class Pair:
    first: str
    second: str
    should_match: bool
    changed: str


def _fill(template: str, values: dict[str, str]) -> str:
    return template.format(**values)


def pairs(n: int = 400, seed: int = 10) -> list[Pair]:
    rng = random.Random(seed)
    out: list[Pair] = []
    for _ in range(n):
        template, slots = rng.choice(TEMPLATES)
        values = {
            "ticker": rng.choice(TICKERS),
            "date": rng.choice(DATES),
            "number": str(rng.randint(10, 9999)),
            "city": rng.choice(CITIES),
            "city2": rng.choice(CITIES),
            "year": str(rng.randint(2019, 2026)),
            "neg": "",
        }
        first = _fill(template, values)
        slot = rng.choice(slots)
        other = dict(values)
        if slot == "neg":
            other["neg"] = "not " if values["neg"] == "" else ""
        elif slot == "ticker":
            other["ticker"] = rng.choice([t for t in TICKERS if t != values["ticker"]])
        elif slot == "date":
            other["date"] = rng.choice([d for d in DATES if d != values["date"]])
        elif slot == "city":
            other["city"] = rng.choice([c for c in CITIES if c != values["city"]])
        elif slot == "year":
            other["year"] = str(int(values["year"]) - 1)
        else:
            other["number"] = str(int(values["number"]) + rng.randint(1, 9))
        out.append(Pair(first, _fill(template, other), False, slot))
        phrased = first
        for old, new in PARAPHRASE.items():
            if phrased.startswith(old):
                phrased = new + phrased[len(old) :]
        if phrased != first:
            out.append(Pair(first, phrased, True, "phrasing"))
    return out
