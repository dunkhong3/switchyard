"""Authenticating a request from either SDK's key header (design section 5.5).

The OpenAI SDK sends `Authorization: Bearer <key>` and the Anthropic SDK
sends `x-api-key: <key>`, and both are accepted. With `auth.mode: none`,
which config validation allows only on a loopback address, every request
runs as the default app with every scope.
"""

from __future__ import annotations

from fastapi import Request

from switchyard.api.keys import ALL_SCOPES, KeyStore
from switchyard.core.config import SwitchyardConfig
from switchyard.core.errors import InvalidApiKey, ModelNotAllowed
from switchyard.execution.gateway import Principal


def presented_key(request: Request) -> str | None:
    header = request.headers.get("authorization")
    if header and header.lower().startswith("bearer "):
        return header[7:].strip() or None
    return request.headers.get("x-api-key") or None


async def authenticate(
    request: Request, config: SwitchyardConfig, keys: KeyStore | None, scope: str = "chat"
) -> Principal:
    override = request.headers.get("x-switchyard-app")
    if config.auth.mode == "none":
        return Principal(key_id="none", app=override or "default", scopes=ALL_SCOPES)
    key = presented_key(request)
    if key is None or keys is None:
        raise InvalidApiKey("missing API key")
    record = await keys.verify(key)
    if record is None:
        raise InvalidApiKey("invalid API key")
    if not record.has_scope(scope):
        raise ModelNotAllowed(f"this key lacks the {scope} scope")
    app = record.default_app
    if override and override != app:
        if not record.may_use_app(override):
            raise ModelNotAllowed(f"this key may not use app {override}")
        app = override
    return Principal(
        key_id=record.id,
        app=app,
        allowed_models=record.allowed_models,
        budget_ids=record.budget_ids,
        scopes=record.scopes,
    )
