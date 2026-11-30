from __future__ import annotations

import pytest

from switchyard.core.redact import mask_secret, redact_text, redact_value, truncate_upstream_body

# Samples are built at run time from repeated characters, so they have the
# shape of a key without being one, and secret scanners do not flag them.
SAMPLES = {
    "anthropic_key": "sk-ant-" + "a" * 40,
    "openrouter_key": "sk-or-" + "b" * 40,
    "openai_key": "sk-proj-" + "c" * 40,
    "switchyard_key": "syk_" + "d" * 43,
    "hf_token": "hf_" + "e" * 34,
    "aws_key_id": "AKIA" + "F" * 16,
    "google_key": "AIza" + "g" * 35,
    "jwt": "eyJ" + "h" * 20 + "." + "i" * 20 + "." + "j" * 20,
}


@pytest.mark.parametrize(("kind", "secret"), sorted(SAMPLES.items()))
def test_each_key_shape_is_redacted(kind: str, secret: str) -> None:
    out = redact_text(f"before {secret} after")
    assert secret not in out
    assert f"[redacted:{kind}]" in out


def test_bearer_tokens_are_redacted() -> None:
    out = redact_text("Authorization: Bearer " + "k" * 30)
    assert "k" * 30 not in out


def test_redact_value_hides_secret_named_keys_and_recurses() -> None:
    event = {
        "api_key": "plain-looking",  # pragma: allowlist secret
        "nested": {"authorization": "x"},
        "items": ["sk-ant-" + "z" * 20],
        "n": 3,
    }
    out = redact_value(event)
    assert out["api_key"] == "[redacted]"
    assert out["nested"]["authorization"] == "[redacted]"
    assert "z" * 20 not in out["items"][0]
    assert out["n"] == 3


def test_mask_and_truncate() -> None:
    assert mask_secret(None) == ""
    assert mask_secret("short") == "****"
    assert mask_secret("abcdefghijkl") == "****ijkl"
    long = "x" * 600 + " sk-ant-" + "q" * 30
    out = truncate_upstream_body(long, limit=500)
    assert out.endswith("more chars]")
    assert "sk-ant-" not in truncate_upstream_body("key sk-ant-" + "q" * 30)
