"""The conservative detector of personal data (design section 16.3)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from switchyard.core.types import (
    CanonicalRequest,
    Message,
    SystemBlock,
    TextPart,
    ToolCall,
    ToolResultPart,
    ToolSpec,
)
from switchyard.privacy.pii import kinds_in, luhn, personal_data


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("write to alice.smith+news@example.co.uk today", "email"),
        ("call (415) 555-0123 after five", "phone"),
        ("call +1 415-555-0123 after five", "phone"),
        ("the SSN on file is 123-45-6789", "ssn"),
        ("card 4111 1111 1111 1111 expires soon", "card"),
        ("card 5555-5555-5555-4444", "card"),
        ("my key is sk-proj-abcdefghij0123456789", "api_key"),  # pragma: allowlist secret
        ("aws AKIAABCDEFGHIJKLMNOP here", "api_key"),  # pragma: allowlist secret
        # Regression: these kinds were missed because the detector looked only for the ones above.
        ("reach me on +14155550123 tonight", "phone"),
        ("our office is +44 20 7946 0958", "phone"),
        ("phone: 4155550123", "phone"),
        ("call me at 07911 123456", "phone"),
        ("she lives at 221B Baker Street now", "address"),
        ("ship it to 350 5th Ave, please", "address"),
        ("1600 Amphitheatre Parkway", "address"),
        ("send it to Springfield, IL 62704", "address"),
        ("the London office is at SW1A 1AA", "address"),
        ("pay into DE89 3704 0044 0532 0130 00", "iban"),
        ("IBAN GB82WEST12345698765432", "iban"),
        ("date of birth: 04/07/1986", "date_of_birth"),
        ("DOB 1990-02-11", "date_of_birth"),
        ("born on March 3, 1975", "date_of_birth"),
    ],
)
def test_each_kind_of_personal_data_is_found(text: str, kind: str) -> None:
    assert kind in kinds_in(text)


@pytest.mark.parametrize(
    "text",
    [
        "event 01a25316-a85b-78fb-b522-0bf0859e7484 on host-5",
        "placed 2026-12-08T06:31:08Z, and order 1042 was refunded 23.50",
        "logged at epoch 1765180268000 milliseconds",
        "4111 1111 1111 1112 fails the Luhn check",
        "a risk-management-framework for the task-scheduling-service",
        "version 10.20.30.40 at 192.168.1.100",
        "a total of 1,234,567.89 dollars",
        "the local number 555-0123 has no area code",
        "000-12-3456 is not a valid SSN",
        "the sum came to +12345, which is five digits",
        "a delta of +3.5 and +1234567 rows",
        "step 3 then read the report",
        "call the tool 3 times with ids 1234567890 and 9876543210",
        "GB82WEST12345698765431 fails its checksum",
        "the build ABC1 2DE shipped",
        "born 1990, measured on 2026-02-11",
        "go to section 4 Results and table 12",
    ],
)
def test_identifiers_of_agent_traffic_are_not_personal(text: str) -> None:
    assert kinds_in(text) == set()


def test_luhn_accepts_real_card_checksums_only() -> None:
    assert luhn("4111111111111111")
    assert luhn("378282246310005")
    assert not luhn("4111111111111112")


def test_every_text_a_request_carries_is_read_but_its_tool_schemas() -> None:
    def request(messages: list[Message], **fields: object) -> CanonicalRequest:
        return CanonicalRequest.model_validate(
            {
                "request_id": "r",
                "received_at": datetime(2026, 12, 8, tzinfo=UTC),
                "app": "default",
                "key_id": "k",
                "inbound": "openai_chat",
                "requested_model": "fake/large",
                "messages": messages,
                **fields,
            }
        )

    hello = [Message(role="user", parts=[TextPart(text="hello")])]
    system = [SystemBlock(parts=[TextPart(text="reply to a@b.co")])]
    assert personal_data(request(hello, system=system)) == {"email"}
    called = Message(
        role="assistant",
        tool_calls=[ToolCall(id="c", name="lookup", arguments='{"phone": "415-555-0123"}')],
    )
    answered = Message(
        role="tool",
        parts=[ToolResultPart(tool_call_id="c", content=[TextPart(text="SSN 123-45-6789")])],
    )
    assert personal_data(request([*hello, called, answered])) == {"phone", "ssn"}
    # A tool's schema is the client's own code, not personal data, so it is not read.
    tool = ToolSpec(name="mail", description="writes to x@example.com")
    assert personal_data(request(hello, tools=[tool])) == set()
