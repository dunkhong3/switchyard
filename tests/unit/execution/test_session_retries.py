"""Which requests of a session count as the client asking again, a trouble signal (M28)."""

from __future__ import annotations

from typing import Any

from support.requests import request, user
from switchyard.context.sessions import Session
from switchyard.core.types import CanonicalRequest, RoutingControls
from switchyard.execution.routing import note_request


def asked(request_id: str, **changes: Any) -> CanonicalRequest:
    return request(user("Refund order 3001.")).model_copy(
        update={"request_id": request_id, **changes}
    )


def test_only_a_client_that_asks_again_is_a_retry() -> None:
    session = Session(key="s", app="default", created=0.0, last_seen=0.0)
    note_request(session, asked("r1"), "same")
    # The same request routed again, which a degraded approval does.
    note_request(session, asked("r1"), "same")
    # The extra answers of a request with `n` above one.
    note_request(session, asked("r2", sample_of="r1"), "same")
    assert session.retries == 0
    # A request held for its approval, which goes on once it has one.
    approved = RoutingControls(approval_id="apr_1")
    note_request(session, asked("r3", controls=approved), "same")
    assert session.retries == 0
    note_request(session, asked("r4"), "same")
    assert session.retries == 1
    note_request(session, asked("r5"), "the next step")
    note_request(session, asked("r6"), "the next step")
    assert session.retries == 2
