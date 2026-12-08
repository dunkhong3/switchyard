"""A conservative detector of personal data in a request (design section 16.3).

It looks for email addresses, phone numbers written with separators, US social
security numbers, card numbers that pass the Luhn check and the shapes of API
keys, in every text a request carries, which is its system prompt, its
messages, the results of its tool calls and the arguments of the calls a model
made. It is conservative in the sense that it would rather miss an odd
spelling than flag an identifier, so a phone number needs its separators, a
card number has to start where card numbers start and pass the Luhn check, and
a key needs one of the prefixes that real keys start with and must not sit
inside a longer word, which keeps the UUIDs, dates, timestamps and order
numbers of agent traffic from looking personal.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from switchyard.core.redact import SECRET_PATTERNS
from switchyard.core.types import CanonicalRequest, TextPart, ToolResultPart

EMAIL = re.compile(
    r"(?<![\w.%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w-])"
)
PHONE = re.compile(
    r"(?<![\w+])(?:\+\d{1,3}[ .-])?(?:\(\d{3}\) ?|\d{3}[ .-])\d{3}[ .-]\d{4}(?![\w-])"
)
SSN = re.compile(r"(?<![\w-])(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?![\w-])")
# Card numbers start with 2 to 6, which leaves out epoch timestamps and most long IDs.
CARD = re.compile(r"(?<![\w-])[2-6](?:[ -]?\d){12,18}(?![\w-])")
# The secret shapes the log redaction knows, but only where a key starts a word, so a
# phrase such as 'risk-management-framework' is not read as an 'sk-' key.
KEYS = tuple(
    re.compile(r"(?<![\w-])" + pattern.pattern.removeprefix("(?i)"), pattern.flags)
    for _, pattern in SECRET_PATTERNS
)


def luhn(digits: str) -> bool:
    """Whether a string of digits passes the Luhn checksum that card numbers carry."""
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch) * (2 if i % 2 else 1)
        total += d - 9 if d > 9 else d
    return total % 10 == 0


def kinds_in(text: str) -> set[str]:
    """The kinds of personal data a text holds, such as 'email' or 'card'."""
    found: set[str] = set()
    for kind, pattern in (("email", EMAIL), ("phone", PHONE), ("ssn", SSN)):
        if pattern.search(text):
            found.add(kind)
    for match in CARD.finditer(text):
        digits = re.sub(r"[ -]", "", match.group())
        if 13 <= len(digits) <= 19 and luhn(digits):
            found.add("card")
            break
    if any(key.search(text) for key in KEYS):
        found.add("api_key")
    return found


def texts(req: CanonicalRequest) -> Iterator[str]:
    """Every text a request carries, which is everything a model would read but its tool schemas."""
    for block in req.system:
        for part in block.parts:
            yield part.text
    for message in req.messages:
        for part in message.parts:
            if isinstance(part, TextPart):
                yield part.text
            elif isinstance(part, ToolResultPart):
                yield from (p.text for p in part.content if isinstance(p, TextPart))
        for call in message.tool_calls:
            yield call.arguments


def personal_data(req: CanonicalRequest) -> set[str]:
    """The kinds of personal data anywhere in a request, which is empty for most requests."""
    found: set[str] = set()
    for text in texts(req):
        found |= kinds_in(text)
    return found
