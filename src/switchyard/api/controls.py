"""Routing controls sent as `x-switchyard-*` headers, merged under the body's `switchyard` field.

Precedence, highest first, is the body field, then the header, then key,
app and global defaults (design section 5.3), so this module only fills in
fields the body left unset. A header with a value of the wrong type is a 400
naming the header, just as an unknown body field is.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from switchyard.core.errors import InvalidRequestError
from switchyard.core.types import RoutingControls

HEADER_FIELDS: dict[str, str] = {
    "x-switchyard-policy": "policy",
    "x-switchyard-task": "task",
    "x-switchyard-role": "role",
    "x-switchyard-session": "session_id",
    "x-switchyard-quality-floor": "quality_floor",
    "x-switchyard-reference-model": "reference_model",
    "x-switchyard-max-cost-usd": "max_cost_usd",
    "x-switchyard-latency-slo-ms": "latency_slo_ms",
    "x-switchyard-sensitivity": "sensitivity",
    "x-switchyard-lease": "lease_id",
    "x-switchyard-approval-id": "approval_id",
    "x-switchyard-dry-run": "dry_run",
}


def merge_header_controls(controls: RoutingControls, headers: Mapping[str, str]) -> RoutingControls:
    set_in_body = controls.model_fields_set
    updates: dict[str, Any] = {}
    for header, field in HEADER_FIELDS.items():
        value = headers.get(header)
        if value is not None and field not in set_in_body:
            updates[field] = value.lower() in ("1", "true", "yes") if field == "dry_run" else value
    if not updates:
        return controls
    try:
        return RoutingControls.model_validate(
            {**controls.model_dump(exclude_unset=True), **updates}
        )
    except ValidationError as exc:
        first = exc.errors()[0]
        field = str(first["loc"][0]) if first["loc"] else "switchyard"
        header = next((h for h, f in HEADER_FIELDS.items() if f == field), field)
        raise InvalidRequestError(f"header {header}: {first['msg']}", param=header) from exc
