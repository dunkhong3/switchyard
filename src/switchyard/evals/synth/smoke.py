"""The `smoke` suite, 60 items generated in the repository across five tasks (design section 14.1).

Every item carries its own task, gold answer, scorer and acceptability rule,
so one small suite exercises extraction, classification, arithmetic, tool
calls and plain replies, which are the tasks the fake models have planted
skills for. Items come from a seeded generator, so their IDs and content
are the same on every machine.
"""

from __future__ import annotations

import random
from typing import Any

from switchyard.evals.suites import Item, Suite, generator

PER_TASK = 12
VENDORS = ["Acme Tools", "Blue Harbor", "Cedar Labs", "Delta Foods", "Evergreen Ltd", "Fjord Media"]
REVIEWS = {
    "positive": [
        "I loved it and would buy it again",
        "Works perfectly, great value",
        "Fantastic service",
    ],
    "negative": [
        "It broke after one day",
        "Terrible support and slow delivery",
        "A waste of money",
    ],
    "neutral": ["It arrived on Tuesday", "The box was blue", "It does what the label says"],
}
CITIES = ["Paris", "Lisbon", "Osaka", "Lima", "Nairobi", "Oslo"]
ZONES = ["Europe/Berlin", "Asia/Tokyo", "America/Chicago", "Africa/Cairo"]
WORDS = ["copper", "meadow", "lantern", "harbor", "violet", "summit", "pebble", "orbit"]
TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Current time in an IANA time zone",
            "parameters": {
                "type": "object",
                "properties": {"timezone": {"type": "string"}},
                "required": ["timezone"],
            },
        },
    },
]
INVOICE_SCHEMA = {
    "type": "object",
    "properties": {
        "vendor": {"type": "string"},
        "date": {"type": "string"},
        "total": {"type": "number"},
    },
    "required": ["vendor", "date", "total"],
    "additionalProperties": False,
}


def _user(text: str) -> list[dict[str, Any]]:
    return [{"role": "user", "content": text}]


@generator("smoke")
def smoke(suite: Suite) -> list[Item]:
    rng = random.Random(suite.sample.seed)
    items: list[Item] = []
    for i in range(PER_TASK):
        vendor = rng.choice(VENDORS)
        date = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        total = round(rng.uniform(10, 900), 2)
        items.append(
            Item(
                id=f"extract-{i:02d}",
                messages=_user(
                    f"Invoice from {vendor} dated {date} for a total of {total} dollars. "
                    "Extract the vendor, the date and the total."
                ),
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "invoice", "schema": INVOICE_SCHEMA, "strict": True},
                },
                gold={"vendor": vendor, "date": date, "total": total},
                task="extract",
                scorer={"type": "schema_fields", "schema": INVOICE_SCHEMA},
                acceptable="valid and f1 == 1",
            )
        )
    for i in range(PER_TASK):
        label = rng.choice(sorted(REVIEWS))
        review = rng.choice(REVIEWS[label])
        items.append(
            Item(
                id=f"classify-{i:02d}",
                messages=_user(
                    "Classify the sentiment of this review as positive, negative or neutral, "
                    f"and reply with the label only: {review}"
                ),
                gold=label,
                choices=sorted(REVIEWS),
                task="classify",
                scorer={"type": "exact"},
            )
        )
    for i in range(PER_TASK):
        a, b = rng.randint(3, 40), rng.randint(3, 40)
        items.append(
            Item(
                id=f"reason-{i:02d}",
                messages=_user(
                    f"There are {a} boxes with {b} apples in each box. How many apples are "
                    "there in all? End with 'Answer: <number>'."
                ),
                gold=str(a * b),
                task="reason",
                scorer={"type": "numeric", "extract": r"Answer:\s*(-?[\d,.]+)"},
            )
        )
    for i in range(PER_TASK):
        if rng.random() < 0.5:
            city = rng.choice(CITIES)
            text, call = (
                f"What is the weather in {city} right now?",
                {"name": "get_weather", "arguments": {"city": city}},
            )
        else:
            zone = rng.choice(ZONES)
            text, call = (
                f"What time is it in the {zone} zone?",
                {"name": "get_time", "arguments": {"timezone": zone}},
            )
        items.append(
            Item(
                id=f"tool-{i:02d}",
                messages=_user(text),
                tools=TOOLS,
                gold=[call],
                task="tool_step",
                scorer={"type": "ast_match"},
            )
        )
    for i in range(PER_TASK):
        word = rng.choice(WORDS)
        items.append(
            Item(
                id=f"chat-{i:02d}",
                messages=_user(f"Reply with only the word {word}, in lower case."),
                gold=word,
                task="chat",
                scorer={"type": "exact"},
            )
        )
    return items
