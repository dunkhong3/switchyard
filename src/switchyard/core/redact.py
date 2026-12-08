"""Redaction of secret-shaped strings, which runs on every log line and exception message.

The patterns match the key shapes design section 16.2 names, which are
OpenAI and Anthropic keys, our own `syk_` client keys, Hugging Face tokens,
AWS access key IDs, bearer tokens and JWTs. Each match is replaced by a
marker that keeps only the key's kind, so a leaked log line says what leaked
without leaking it again.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, cast

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("anthropic_key", re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}")),
    ("openrouter_key", re.compile(r"sk-or-[A-Za-z0-9_\-]{16,}")),
    ("openai_key", re.compile(r"sk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{16,}")),
    ("switchyard_key", re.compile(r"syk_[A-Za-z0-9_\-]{20,}")),
    ("hf_token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("aws_key_id", re.compile(r"(?:AKIA|ASIA)[A-Z0-9]{16}")),
    ("google_key", re.compile(r"AIza[0-9A-Za-z_\-]{30,}")),
    ("jwt", re.compile(r"eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}")),
    ("bearer", re.compile(r"(?i)(?<=bearer )[A-Za-z0-9_\-.=+/]{12,}")),
)

_SECRET_KEYS = re.compile(
    r"(?i)(api[_-]?key|authorization|x-api-key|secret|token|password|pepper|cookie)"
)


def redact_text(text: str) -> str:
    """Replace every secret-shaped substring with a `[redacted:kind]` marker."""
    for kind, pattern in SECRET_PATTERNS:
        text = pattern.sub(f"[redacted:{kind}]", text)
    return text


def redact_value(value: Any, key: str | None = None) -> Any:
    """Redact a value from a log event, recursing into mappings and sequences.

    A value stored under a key that names a secret, such as `api_key` or
    `authorization`, is hidden whatever it looks like, because a secret of an
    unknown shape would slip past the patterns.
    """
    if key is not None and _SECRET_KEYS.search(key) and isinstance(value, str | bytes):
        return "[redacted]"
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, Mapping):
        mapping = cast(Mapping[Any, Any], value)
        return {k: redact_value(v, str(k)) for k, v in mapping.items()}
    if isinstance(value, list | tuple):
        items = cast(list[Any], value)
        return [redact_value(v) for v in items]
    return value


def mask_secret(secret: str | None) -> str:
    """Show only the last four characters of a secret, as `config show` does."""
    if not secret:
        return ""
    return "****" + secret[-4:] if len(secret) > 8 else "****"


def truncate_upstream_body(body: str, limit: int = 500) -> str:
    """Cut and redact an upstream error body before logging it, since it may echo the prompt."""
    clipped = body if len(body) <= limit else body[:limit] + f"... [{len(body) - limit} more chars]"
    return redact_text(clipped)
