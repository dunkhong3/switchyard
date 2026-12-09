"""A conservative detector of personal data in a request (design section 16.3).

It looks for email addresses, phone numbers, postal addresses, US social
security numbers, card numbers that pass the Luhn check, bank account numbers
in the IBAN form that pass its checksum, dates of birth and the shapes of API
keys, in every text a request carries, which is its system prompt, its
messages, the results of its tool calls and the arguments of the calls a model
made. It is conservative in the sense that it would rather miss an odd
spelling than flag an identifier, so the UUIDs, dates, timestamps and order
numbers of agent traffic do not look personal. A phone number needs its
separators, or a plus sign and country code before eight to fifteen digits,
or a word such as 'phone' or 'call' just before it. A street address needs a
house number, a capitalized street name and a street type such as 'Street' or
'Ave', a US city needs its state's code and a ZIP code after it, and a UK
postcode needs the letters that real postcodes use. A card number has to start
where card numbers start and pass the Luhn check, an IBAN has to pass its own
check, a date of birth needs a phrase that says so, and a key needs one of the
prefixes that real keys start with and must not sit inside a longer word.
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
# A number in the international form, whose plus sign and country code make it a phone
# number however its digits are grouped, if it has eight to fifteen of them.
INTERNATIONAL = re.compile(r"(?<![\w+])\+[1-9][\d ().-]{6,20}\d(?![\w-])")
# A number of nine to fifteen digits shortly after a word that says it is a phone number.
PHONE_WORD = re.compile(
    r"(?i)\b(?:phone|tel|telephone|mobile|cell|fax|whatsapp|sms|call me|call us|call)"
    r"\b[^\d\n]{0,16}(\+?\d[\d ().-]{7,20}\d)(?![\w-])"
)
STREET_TYPES = (
    "Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Place|Pl|"
    "Terrace|Ter|Parkway|Pkwy|Circle|Cir|Highway|Hwy|Square|Sq"
)
STREET = re.compile(
    r"(?<![\w-])\d{1,6}[A-Z]?\s+(?:[NSEW]\.?\s+)?"
    r"(?:(?:[A-Z][a-z]+|\d{1,3}(?:st|nd|rd|th))\s+){1,3}"
    rf"(?:{STREET_TYPES})\b"
)
US_STATES = (
    "AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|NE|NV|NH|"
    "NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC"
)
CITY_ZIP = re.compile(
    rf"\b[A-Z][a-z]+(?:[ -][A-Z][a-z]+)*,\s*(?:{US_STATES})\s+\d{{5}}(?:-\d{{4}})?(?![\w-])"
)
# The letters a UK postcode may use in each place, which few other codes share.
POSTCODE = re.compile(r"(?<![\w-])[A-PR-UWYZ][A-HK-Y]?\d[A-Z\d]?\s\d[ABD-HJLNP-UW-Z]{2}(?![\w-])")
IBAN = re.compile(r"(?<![\w-])[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?(?![\w-])")
DOB = re.compile(
    r"(?i)\b(?:date of birth|birth ?date|born on|d\.?o\.?b\.?)\W{0,5}"
    r"(?:\d{1,4}[/.-]\d{1,2}[/.-]\d{1,4}|[A-Z][a-z]+ \d{1,2},? \d{4}|\d{1,2} [A-Z][a-z]+ \d{4})"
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


def iban_ok(text: str) -> bool:
    """Whether an IBAN passes its checksum, which moves the first four characters to the end,
    reads letters as 10 to 35, and leaves 1 when divided by 97."""
    code = text.replace(" ", "")
    if not 15 <= len(code) <= 34:
        return False
    moved = code[4:] + code[:4]
    return int("".join(str(int(ch, 36)) for ch in moved)) % 97 == 1


def _digits(text: str) -> int:
    return sum(ch.isdigit() for ch in text)


def kinds_in(text: str) -> set[str]:
    """The kinds of personal data a text holds, such as 'email' or 'card'."""
    found: set[str] = set()
    for kind, pattern in (
        ("email", EMAIL),
        ("phone", PHONE),
        ("ssn", SSN),
        ("address", STREET),
        ("address", CITY_ZIP),
        ("address", POSTCODE),
        ("date_of_birth", DOB),
    ):
        if pattern.search(text):
            found.add(kind)
    if any(8 <= _digits(m.group()) <= 15 for m in INTERNATIONAL.finditer(text)) or any(
        9 <= _digits(m.group(1)) <= 15 for m in PHONE_WORD.finditer(text)
    ):
        found.add("phone")
    if any(iban_ok(m.group()) for m in IBAN.finditer(text)):
        found.add("iban")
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
