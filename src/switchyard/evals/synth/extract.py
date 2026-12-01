"""The `extract_synth` suite, news-style extraction with known fields (design section 14.1).

Each item is a short article filled in from a template, so the fields to
extract are known exactly, and the answer is scored on JSON Schema
validity and on how many fields match, as an F1 score.
"""

from __future__ import annotations

import random
from typing import Any

from switchyard.evals.suites import Item, Suite, generator

COMPANIES = [
    "Northwind",
    "Contoso",
    "Fabrikam",
    "Tailspin",
    "Litware",
    "Proseware",
    "Adatum",
    "Wingtip",
]
PEOPLE = ["Maria Lopez", "Chen Wei", "Amara Okafor", "Lars Nilsson", "Priya Raman", "Tom Becker"]
CITIES = ["Toronto", "Melbourne", "Cape Town", "Munich", "Seoul", "Bogota", "Dublin"]
TEMPLATES = [
    "{company} said on {date} that it will open a new office in {city}, led by {person}, "
    "with an investment of {amount} million dollars.",
    "In {city} on {date}, {person} announced that {company} had agreed a deal worth "
    "{amount} million dollars.",
    "{person}, speaking for {company} in {city}, confirmed on {date} a budget of "
    "{amount} million dollars for the coming year.",
]
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "company": {"type": "string"},
        "person": {"type": "string"},
        "city": {"type": "string"},
        "date": {"type": "string"},
        "amount_million_usd": {"type": "number"},
    },
    "required": ["company", "person", "city", "date", "amount_million_usd"],
    "additionalProperties": False,
}


@generator("extract_synth")
def extract_synth(suite: Suite) -> list[Item]:
    rng = random.Random(suite.sample.seed)
    items: list[Item] = []
    for i in range(300):
        fields = {
            "company": rng.choice(COMPANIES),
            "person": rng.choice(PEOPLE),
            "city": rng.choice(CITIES),
            "date": f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
            "amount": round(rng.uniform(1, 500), 1),
        }
        article = rng.choice(TEMPLATES).format(**fields)
        gold = {
            "company": fields["company"],
            "person": fields["person"],
            "city": fields["city"],
            "date": fields["date"],
            "amount_million_usd": fields["amount"],
        }
        messages: list[dict[str, Any]] = []
        if suite.prompt.system:
            messages.append({"role": "system", "content": suite.prompt.system})
        messages.append({"role": "user", "content": suite.prompt.template.format(question=article)})
        items.append(
            Item(
                id=f"extract-{i:03d}",
                messages=messages,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "article", "schema": SCHEMA, "strict": True},
                },
                gold=gold,
                scorer={"type": "schema_fields", "schema": SCHEMA},
            )
        )
    return items
