"""System prompts that hold something new with every session, for the replay of cold starts (ADR 0056).

A review found that the router loses a role as soon as its prompt holds a
customer's name or a written date, because a role was a hash of the whole system
prompt and its tools. Each `Prompts` here says what the prompts of an install
hold beside the text of their role, and makes the first request of each session
from it, so that the replay can send the same sessions with other prompts.

The names, the sentences and the words of the looked-up texts are all made up.
Every session draws its own from the seed of its install and from its place
there, so the prompts are the same whichever rule plays them.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

from switchyard.bench.labels import agent_request
from switchyard.core.types import CanonicalRequest
from switchyard.routing.features import system_text

# Plain strings, which are easier to read than three long lists.
_FIRST = """
Aisha Anna Ben Boris Carla Chen David Dora Elena Frank Grace Hugo Irene Jack Karen Liam Maria Nils
Olga Peter Quinn Rosa Sam Tina Umar Vera Walter Xenia Yusuf Zoe
"""
_LAST = """
Brown Chen Costa Duarte Fischer Garcia Haddad Hansen Ivanov Jones Kim Kowalski Lindberg Lopez Moreau
Muller Nguyen Novak Okafor Patel Petrov Romano Rossi Silva Singh Smith Tanaka Walsh Weber Yilmaz
"""
_WORDS = """
about after always amber apple arrives attic autumn basket before behind blue boat bridge bright
builds button candle carpet castle changes cheese city clock closes coffee cold copper corner cotton
daily deep desk door early east engine evening every farmer fast field first follows forest fresh
garden glass green harbor heavy holds honey hotel island keeps kitchen ladder large late leaves lemon
letter light linen long market meadow mirror morning moves narrow near never north often old opens
orange order outside paper pencil pepper pocket quiet rain reads red river road roof round salt
season shop short silver simple slow small soup south spring station stone street sugar summer table
takes tea ticket tower train turns under valley village walks wall warm water west when while white
wide window winter with wood works yellow
"""
FIRST_NAMES, LAST_NAMES, WORDS = (x.split() for x in (_FIRST, _LAST, _WORDS))
# What six roles that share one set of tools do, which is one sentence of each prompt.
SENTENCES = (
    "You settle disputes in which several orders, refunds and payments have to add up.",
    "You look up where a parcel is and tell the customer when it will arrive.",
    "You change the address of an order that has not left the warehouse yet.",
    "You send a copy of an old invoice to the address that the customer gives you.",
    "You check whether an article is in stock and reserve it for two days.",
    "You write down a complaint and say which colleague will call the customer back.",
)
# The same six in so few words that their prompts hardly differ.
SHORT_SENTENCES = (
    "You settle disputes about payments.",
    "You track parcels for customers.",
    "You change addresses on orders.",
    "You resend invoices on request.",
    "You reserve articles in stock.",
    "You take down complaints politely.",
)
# How many passages of 15 words an app can look up again and again, and how many a prompt holds.
PASSAGES = 100
HELD = 3
# How many customers an app has whose details it puts into the prompt.
CUSTOMERS = 50


def _words(rng: random.Random, many: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(many))


def _passage(rng: random.Random) -> str:
    """One of the passages, of which the first few come up far more often than the rest."""
    which = min(int(rng.paretovariate(0.8)), PASSAGES)
    return _words(random.Random(f"passage {which}"), 15)


def _details(rng: random.Random) -> str:
    """What an app knows of one of its customers, who come equally often, each with the same."""
    its = random.Random(f"customer {rng.randrange(CUSTOMERS)}")
    first, last = its.choice(FIRST_NAMES), its.choice(LAST_NAMES)
    city, street, plan = (its.choice(WORDS) for _ in range(3))
    return (
        f"The customer is {first} {last}, {first}.{last}@{city}.com, who lives in {city} at "
        f"{street} street {its.randrange(1, 200)}, pays for the {plan} plan and last bought "
        f"{_words(its, 3)}."
    )


@dataclass(frozen=True)
class Prompts:
    """What the system prompt of a session holds beside the fixed text of its role."""

    says: str
    name: bool = False
    date: bool = False
    # How many words the app looked up for it, and whether it does that for the hard role alone.
    looked_up: int = 0
    hard_alone: bool = False
    # Whether it holds passages that other prompts hold as well, or the details of a customer.
    passages: bool = False
    details: bool = False
    # Whether all roles have the same tools and differ in one sentence of their prompt, whether that
    # is a short one, and how many roles each of them stands for then.
    same_tools: bool = False
    short: bool = False
    copies: int = 1
    # Whether the app names the role itself.
    named: bool = False
    # Whether each prompt is written anew, so that no two share anything.
    anew: bool = False

    def session(
        self,
        role: str,
        fixed: CanonicalRequest,
        which: int,
        *,
        hard: bool,
        rng: random.Random,
        now: datetime,
    ) -> tuple[str, CanonicalRequest]:
        """The role of a session and its first request, where `fixed` is the one that the role
        always sends when nothing changes, and `which` is its number among the roles."""
        said = [system_text(fixed)]
        if self.date:
            said.insert(0, f"Today is {now:%A, %B} {now.day}, {now.year}.")
        if self.same_tools and self.copies == 1:
            said.append((SHORT_SENTENCES if self.short else SENTENCES)[which])
        elif self.same_tools:
            role = f"{role} {rng.randrange(self.copies)}"
            said.append(f"You {_words(random.Random(role), 11)}.")
        if self.name:
            said.append(f"The customer is {rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}.")
        if self.looked_up and (hard or not self.hard_alone):
            said.append(f"Notes: {_words(rng, self.looked_up)}.")
        if self.passages:
            said.append(f"Notes: {' '.join(_passage(rng) for _ in range(HELD))}.")
        if self.details:
            said.append(_details(rng))
        if self.anew:
            said = [f"{_words(rng, 60)}."]
        tools = [] if self.same_tools else [t.name for t in fixed.tools]
        request = agent_request("prompt", " ".join(said), "", tools)
        if self.named:
            request.controls.role = role
        return role, request


# What the prompts of an install may hold, of which the first is what every other replay plays.
PROMPTS: Mapping[str, Prompts] = {
    "same": Prompts("The same prompt every time"),
    "name": Prompts("A customer's name", name=True),
    "date": Prompts("The day's date, written out", date=True),
    "words_40": Prompts("40 words that the app looked up", looked_up=40),
    "words_400": Prompts("400 words that the app looked up", looked_up=400),
    "hard_words_40": Prompts(
        "40 such words in the prompts of the hard role alone", looked_up=40, hard_alone=True
    ),
    "passages": Prompts(
        "A customer's name and three of 100 passages that come back", name=True, passages=True
    ),
    "details": Prompts("The details of one of 50 customers, who come back", details=True),
    "anew": Prompts("A prompt that shares nothing with any other", anew=True),
    "named": Prompts("A customer's name, and the app names the role", name=True, named=True),
    "six_same": Prompts(
        "Six roles with the same tools, the same prompt every time", same_tools=True
    ),
    "six_name": Prompts(
        "Six roles with the same tools, a customer's name", same_tools=True, name=True
    ),
    "six_date": Prompts(
        "Six roles with the same tools, the day's date", same_tools=True, date=True
    ),
    "six_words_40": Prompts(
        "Six roles with the same tools, 40 looked-up words", same_tools=True, looked_up=40
    ),
    "six_close": Prompts(
        "Six such roles that differ in a few words, the same prompt every time",
        same_tools=True,
        short=True,
    ),
    "six_close_name": Prompts(
        "Six such roles that differ in a few words, a customer's name",
        same_tools=True,
        short=True,
        name=True,
    ),
    "thirty_same": Prompts(
        "30 roles with the same tools, the same prompt every time", same_tools=True, copies=5
    ),
    "thirty_name": Prompts(
        "30 roles with the same tools, a customer's name", same_tools=True, copies=5, name=True
    ),
}
