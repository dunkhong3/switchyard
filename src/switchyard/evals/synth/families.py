"""Synthetic task families for the router bootstrap (design section 14.11).

Each family draws its answer first and then renders a prompt that implies
it, so the gold answer is exact and a program can score it. Every item
records its template, which is the unit the train, validation and test
splits are cut along, and its difficulty knobs. Generators are seeded, so
the same family, count and seed always give the same items, which is why
generated items are never committed.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from typing import Any

from switchyard.evals.suites import Item, Suite, generator

FAMILIES = (
    "synth_extract",
    "synth_classify",
    "synth_reason",
    "synth_json",
    "synth_tools",
    "synth_summary",
    "synth_longctx",
)
TASK_OF = {
    "synth_extract": "extract",
    "synth_classify": "classify",
    "synth_reason": "reason",
    "synth_json": "extract",
    "synth_tools": "tool_step",
    "synth_summary": "summarize",
    "synth_longctx": "qa",
}
NAMES = [
    "Ana Ruiz",
    "Ben Okoro",
    "Chloe Martin",
    "Dev Patel",
    "Elena Novak",
    "Femi Adeyemi",
    "Grace Lin",
]
FIRMS = [
    "Arbor Capital",
    "Beacon Freight",
    "Cobalt Labs",
    "Dune Retail",
    "Ember Energy",
    "Flint Media",
]
PLACES = ["Leeds", "Porto", "Kyoto", "Denver", "Accra", "Gdansk", "Quito"]
FILLER = (
    "The committee met again to review the quarterly plans, and the notes record a long "
    "discussion of staffing, supplier terms and the timing of the next review. "
)


def _messages(text: str, system: str | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
    return [*out, {"role": "user", "content": text}]


def _item(family: str, i: int, template: int, text: str, **kw: Any) -> Item:
    meta = {"template": f"{family}/t{template:02d}", "family": family, **kw.pop("meta", {})}
    return Item(
        id=f"{family}-{i:05d}",
        messages=_messages(text, kw.pop("system", None)),
        task=TASK_OF[family],
        meta=meta,
        **kw,
    )


def _fields_schema(keys: list[str], numeric: set[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {k: {"type": "number" if k in numeric else "string"} for k in keys},
        "required": keys,
        "additionalProperties": False,
    }


EXTRACT_TEMPLATES = [
    "{person} of {firm} told reporters in {place} that revenue reached {amount} million dollars.",
    "In a filing, {firm} said {person} would lead its {place} office, with a budget of {amount} million dollars.",
    "{firm} ({place}) reported {amount} million dollars in sales, according to {person}.",
    "Speaking in {place}, {person} confirmed that {firm} raised {amount} million dollars.",
    "A memo from {person} says {firm} will spend {amount} million dollars on its {place} site.",
    "{amount} million dollars was the figure {person} gave for {firm}'s {place} expansion.",
    "{firm}, based in {place}, named {person} as treasurer after a {amount} million dollar loss.",
    "Analysts in {place} expect {firm} to report {amount} million dollars, {person} said.",
    "Per {person}, the {place} unit of {firm} booked {amount} million dollars last year.",
    "{person} announced that {firm} closed its {place} deal at {amount} million dollars.",
]


@generator("synth_extract")
def synth_extract(suite: Suite) -> list[Item]:
    rng = random.Random(suite.sample.seed)
    keys = ["person", "firm", "place", "amount_million_usd"]
    schema = _fields_schema(keys, {"amount_million_usd"})
    items: list[Item] = []
    for i in range(int(suite.source.get("n", 500))):
        t = rng.randrange(len(EXTRACT_TEMPLATES))
        values = {
            "person": rng.choice(NAMES),
            "firm": rng.choice(FIRMS),
            "place": rng.choice(PLACES),
            "amount": round(rng.uniform(1, 900), 1),
        }
        distractors = rng.randint(0, 3)
        text = EXTRACT_TEMPLATES[t].format(**values) + " " + FILLER * distractors
        gold = {
            "person": values["person"],
            "firm": values["firm"],
            "place": values["place"],
            "amount_million_usd": values["amount"],
        }
        items.append(
            _item(
                "synth_extract",
                i,
                t,
                "Extract the person, the firm, the place and the amount in millions of dollars as JSON.\n\n"
                + text,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "fields", "schema": schema, "strict": True},
                },
                gold=gold,
                scorer={"type": "schema_fields", "schema": schema},
                acceptable="valid and f1 == 1",
                meta={"distractors": distractors},
            )
        )
    return items


CLASSIFY_TEMPLATES = [
    (
        "sentiment",
        "Label the sentiment of this review as positive, negative or neutral: {cue}",
        {
            "positive": ["I loved every minute", "Brilliant and fast"],
            "negative": ["It broke at once", "A total letdown"],
            "neutral": ["It came in a box", "The colour is grey"],
        },
    ),
    (
        "topic",
        "Which topic is this headline about, sport, finance or science: {cue}",
        {
            "sport": ["Late goal seals the cup final", "Sprinter breaks the record"],
            "finance": ["Bond yields climb again", "Bank raises its forecast"],
            "science": ["Telescope spots a new moon", "Study maps the gut biome"],
        },
    ),
    (
        "urgency",
        "Rate the urgency of this ticket as high, medium or low: {cue}",
        {
            "high": ["Production is down for all users", "Data loss in progress"],
            "medium": ["Export is slow since Monday", "One report shows wrong totals"],
            "low": ["Typo on the about page", "Please add a dark theme"],
        },
    ),
    (
        "intent",
        "Is this message a question, a complaint or a compliment: {cue}",
        {
            "question": ["How do I reset my password", "When does the sale end"],
            "complaint": ["My order arrived damaged", "Support never replied"],
            "compliment": ["Your staff were wonderful", "Great job on the update"],
        },
    ),
    (
        "language_tone",
        "Is the tone of this sentence formal, casual or angry: {cue}",
        {
            "formal": ["We kindly request your attendance", "Please find the report attached"],
            "casual": ["hey wanna grab lunch", "cool see ya later"],
            "angry": ["This is completely unacceptable", "I am furious about this"],
        },
    ),
    (
        "priority",
        "Classify this email as action, info or spam: {cue}",
        {
            "action": ["Please sign the contract by Friday", "Approve the budget today"],
            "info": ["The office closes early on Monday", "Minutes from the meeting attached"],
            "spam": ["You won a free cruise", "Claim your prize now"],
        },
    ),
]


@generator("synth_classify")
def synth_classify(suite: Suite) -> list[Item]:
    rng = random.Random(suite.sample.seed)
    items: list[Item] = []
    for i in range(int(suite.source.get("n", 500))):
        t = rng.randrange(len(CLASSIFY_TEMPLATES))
        _, template, labels = CLASSIFY_TEMPLATES[t]
        label = rng.choice(sorted(labels))
        subtle = rng.random() < 0.3
        cue = rng.choice(labels[label]) + (", I suppose" if subtle else "")
        items.append(
            _item(
                "synth_classify",
                i,
                t,
                template.format(cue=cue) + " Reply with the label only.",
                gold=label,
                choices=sorted(labels),
                scorer={"type": "exact"},
                meta={"subtle": subtle},
            )
        )
    return items


def _reason_items(rng: random.Random, t: int) -> tuple[str, float, int]:
    a, b, c = rng.randint(2, 40), rng.randint(2, 40), rng.randint(2, 9)
    steps = rng.randint(2, 4)
    if t == 0:
        return (
            f"A portfolio holds {a} shares at {b} dollars and {c} shares at {a} dollars. What is it worth in dollars?",
            a * b + c * a,
            2,
        )
    if t == 1:
        return (
            f"An order has {a} boxes of {b} items, and {c} boxes are returned. How many items are kept?",
            (a - c) * b if a > c else a * b,
            2,
        )
    if t == 2:
        return (
            f"A train runs {a} km each hour for {c} hours, then {b} km more. How far does it go in km?",
            a * c + b,
            2,
        )
    if t == 3:
        return (
            f"A team works {c} shifts of {a} hours each week for {b} weeks. How many hours is that?",
            c * a * b,
            2,
        )
    if t == 4:
        total = a
        text = f"Start with {a}."
        for _ in range(steps):
            n = rng.randint(2, 12)
            if rng.random() < 0.5:
                total += n
                text += f" Add {n}."
            else:
                total *= n
                text += f" Multiply by {n}."
        return text + " What is the result?", total, steps
    if t == 5:
        return (
            f"Shirts cost {b} dollars each, and buying {c} or more gives {a} dollars off the total. What do {c + 1} shirts cost?",
            b * (c + 1) - a,
            2,
        )
    if t == 6:
        return (
            f"A tank holds {a * 10} litres and drains {c} litres a minute while filling {b} litres a minute. After {a} minutes, how many litres are in it if it started full and cannot overflow?",
            min(a * 10, a * 10 + (b - c) * a),
            3,
        )
    return (
        f"{a} people split a bill of {a * b} dollars and each adds a {c} dollar tip. What does each pay?",
        b + c,
        2,
    )


@generator("synth_reason")
def synth_reason(suite: Suite) -> list[Item]:
    rng = random.Random(suite.sample.seed)
    items: list[Item] = []
    for i in range(int(suite.source.get("n", 500))):
        t = rng.randrange(8)
        text, answer, steps = _reason_items(rng, t)
        items.append(
            _item(
                "synth_reason",
                i,
                t,
                text + " End with 'Answer: <number>'.",
                gold=str(int(answer)),
                scorer={"type": "numeric", "extract": r"Answer:\s*(-?[\d,.]+)"},
                meta={"steps": steps},
            )
        )
    return items


@generator("synth_json")
def synth_json(suite: Suite) -> list[Item]:
    rng = random.Random(suite.sample.seed)
    items: list[Item] = []
    shapes = 8
    for i in range(int(suite.source.get("n", 500))):
        t = rng.randrange(shapes)
        depth = 1 + t % 3
        width = 2 + t // 3
        person = rng.choice(NAMES)
        gold: dict[str, Any] = {"name": person}
        for level in range(depth):
            gold[f"level_{level}"] = {f"field_{w}": rng.randint(1, 99) for w in range(width)}
        schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                **{
                    f"level_{level}": {
                        "type": "object",
                        "properties": {f"field_{w}": {"type": "integer"} for w in range(width)},
                        "required": [f"field_{w}" for w in range(width)],
                    }
                    for level in range(depth)
                },
            },
            "required": ["name", *[f"level_{level}" for level in range(depth)]],
        }
        lines = [f"name is {person}"] + [
            f"{lv}.{k} is {v}"
            for lv, fields in gold.items()
            if isinstance(fields, dict)
            for k, v in fields.items()
        ]
        rng.shuffle(lines)
        items.append(
            _item(
                "synth_json",
                i,
                t,
                "Put these facts into JSON that fits the schema, with nested objects for each level.\n"
                + "\n".join(lines),
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "nested", "schema": schema, "strict": True},
                },
                gold=gold,
                scorer={"type": "schema_fields", "schema": schema},
                acceptable="valid and f1 == 1",
                meta={"depth": depth, "width": width},
            )
        )
    return items


TOOL_VERBS = [
    "get_weather",
    "get_time",
    "convert_currency",
    "lookup_order",
    "book_room",
    "send_invoice",
    "track_parcel",
    "find_flight",
    "check_stock",
    "translate_text",
]


def _tool(name: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": name.replace("_", " "),
            "parameters": {
                "type": "object",
                "properties": {"subject": {"type": "string"}},
                "required": ["subject"],
            },
        },
    }


@generator("synth_tools")
def synth_tools(suite: Suite) -> list[Item]:
    rng = random.Random(suite.sample.seed)
    phrasings = [
        "Please {verb} for {subject}.",
        "Can you {verb} with {subject}?",
        "I need you to {verb}: {subject}.",
        "Use the right tool to {verb} for {subject}.",
        "{subject} needs a {verb} now.",
        "Quickly, {verb} regarding {subject}.",
        "Could you {verb}, the subject is {subject}?",
        "Run {verb} on {subject} for me.",
    ]
    items: list[Item] = []
    for i in range(int(suite.source.get("n", 500))):
        t = rng.randrange(len(phrasings))
        count = rng.choice([3, 5, 10, 20, 30])
        names = rng.sample(TOOL_VERBS * 3, min(count, len(TOOL_VERBS)))
        names = list(dict.fromkeys(names))
        target = rng.choice(names)
        subject = rng.choice(PLACES + FIRMS)
        text = phrasings[t].format(verb=target.replace("_", " "), subject=subject)
        items.append(
            _item(
                "synth_tools",
                i,
                t,
                text,
                tools=[_tool(n) for n in names],
                gold=[{"name": target, "arguments": {"subject": subject}}],
                scorer={"type": "ast_match"},
                meta={"tools": len(names)},
            )
        )
    return items


@generator("synth_summary")
def synth_summary(suite: Suite) -> list[Item]:
    rng = random.Random(suite.sample.seed)
    openers = [
        "Summarize this note in one sentence that keeps every number.",
        "Give a one-sentence summary that keeps the names and figures.",
        "Write a single short sentence summing up the report below.",
        "In one sentence, what does this update say.",
        "Condense the memo into a sentence with its key facts.",
        "Summarize the following briefly, keeping the facts.",
    ]
    items: list[Item] = []
    for i in range(int(suite.source.get("n", 500))):
        t = rng.randrange(len(openers))
        person, firm, place = rng.choice(NAMES), rng.choice(FIRMS), rng.choice(PLACES)
        amount = rng.randint(10, 999)
        facts = [person, firm, place, str(amount)]
        padding = rng.randint(1, 6)
        doc = (
            (FILLER * padding)
            + f"In the end {person} agreed that {firm} would invest {amount} million dollars in {place}. "
            + FILLER
        )
        gold = f"{person} agreed that {firm} will invest {amount} million dollars in {place}."
        items.append(
            _item(
                "synth_summary",
                i,
                t,
                f"{openers[t]}\n\n{doc}",
                gold=gold,
                scorer={"type": "fact_recall", "facts": facts, "max_words": 40},
                acceptable="recall == 1 and within_limit",
                meta={"facts": facts, "padding": padding},
            )
        )
    return items


@generator("synth_longctx")
def synth_longctx(suite: Suite) -> list[Item]:
    rng = random.Random(suite.sample.seed)
    questions = [
        ("code word", "What is the code word mentioned in the document"),
        ("vault number", "Which vault number does the document give"),
        ("meeting city", "In which city is the meeting held, according to the document"),
        ("project name", "What is the name of the project in the document"),
        ("budget figure", "What budget figure, in dollars, does the document state"),
    ]
    words = ["amber", "cobalt", "saffron", "willow", "granite", "lagoon", "ember", "quartz"]
    sizes = [int(x) for x in suite.source.get("doc_tokens", [4_000, 8_000, 16_000])]
    items: list[Item] = []
    for i in range(int(suite.source.get("n", 500))):
        t = rng.randrange(len(questions))
        label, question = questions[t]
        answer = {
            "code word": rng.choice(words),
            "vault number": str(rng.randint(100, 999)),
            "meeting city": rng.choice(PLACES),
            "project name": rng.choice(words).title()
            + " "
            + rng.choice(["Bridge", "Harbor", "Atlas"]),
            "budget figure": str(rng.randint(10, 99) * 1000),
        }[label]
        tokens = rng.choice(sizes)
        repeats = max(1, tokens * 4 // len(FILLER))
        position = rng.randint(0, repeats)
        body = (
            FILLER * position
            + f"Note that the {label} is {answer}. "
            + FILLER * (repeats - position)
        )
        items.append(
            _item(
                "synth_longctx",
                i,
                t,
                f"{body}\n\n{question}? Reply with the answer only.",
                gold=answer,
                scorer={"type": "exact"},
                meta={"doc_tokens": tokens, "depth": round(position / max(repeats, 1), 2)},
            )
        )
    return items


def family_suite(name: str, n: int, seed: int = 7, **source: Any) -> Suite:
    """A suite for one family, built in code, because generated suites are never written to the repository."""
    return Suite(
        name=name,
        source={"synthetic": name, "n": n, **source},
        license="written for this project",
        sample={"n": n, "seed": seed},  # type: ignore[arg-type]
        task=TASK_OF[name],
        scorer={"type": "per_item"},
        params={"temperature": 0, "max_output_tokens": 256, "logprobs": True},
    )


def write_family(name: str, n: int, seed: int, path: Any) -> int:
    """Write a family's items as JSON Lines, which is what `switchyard eval synth` does."""
    from switchyard.evals.suites import Skipped, build

    built = build(family_suite(name, n, seed))
    if isinstance(built, Skipped):
        raise ValueError(built.reason)
    with open(path, "w") as handle:
        for item in built:
            handle.write(json.dumps(item.model_dump(mode="json"), sort_keys=True) + "\n")
    return len(built)


GeneratorFn = Callable[[Suite], list[Item]]
