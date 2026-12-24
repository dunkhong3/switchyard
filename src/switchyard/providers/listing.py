"""A provider's own list of its models, which `switchyard catalog check` compares with ours.

Reading a list is a free call. OpenAI gives each model the moment it was made
in Unix seconds, Anthropic the moment it was released as a timestamp, which
may be the start of 1970 when it does not know, and a server that gives
neither leaves the day unknown. Both send a long list in pages.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, date, datetime
from typing import Any

import httpx

from switchyard.core import jsonio
from switchyard.core.clients import Clients
from switchyard.core.errors import UpstreamServerError
from switchyard.providers.errors import Pattern, classify


def listed_day(item: Mapping[str, Any]) -> date | None:
    """The day that a list gives for a model, or None when it does not know or does not say."""
    if isinstance(seconds := item.get("created"), int):
        day = datetime.fromtimestamp(seconds, UTC).date()
    elif isinstance(moment := item.get("created_at"), str):
        day = datetime.fromisoformat(moment).astimezone(UTC).date()
    else:
        return None
    return day if day.year > 1970 else None


async def list_models(
    clients: Clients,
    url: str,
    *,
    cursor: str,
    backend_id: str,
    patterns: tuple[Pattern, ...],
) -> dict[str, date | None]:
    """Every model on the list at `url`, by the name a request would use, with its day.

    `cursor` is the parameter that asks for the page after a model."""
    found: dict[str, date | None] = {}
    params: dict[str, str] = {}
    while True:
        try:
            resp = await clients.next().get(url, params=params, timeout=httpx.Timeout(30.0))
        except httpx.HTTPError as exc:
            raise UpstreamServerError(
                f"transport error: {type(exc).__name__}", backend_id=backend_id
            ) from exc
        if resp.status_code >= 400:
            raise classify(
                resp.status_code, resp.text, resp.headers, backend_id=backend_id, patterns=patterns
            )
        try:
            page = jsonio.loads(resp.content)
            # Google's own names carry a prefix that a request leaves out.
            found |= {str(m["id"]).removeprefix("models/"): listed_day(m) for m in page["data"]}
        except (ValueError, KeyError, TypeError) as exc:
            raise UpstreamServerError(
                "the answer is not a list of models", backend_id=backend_id
            ) from exc
        last = page.get("last_id")
        if not page.get("has_more") or not last or params.get(cursor) == last:
            return found
        params = {cursor: str(last)}
