"""Provider profiles for the `openai_compat` adapter (design section 6.6).

Many hosts speak the OpenAI Chat format with small differences, such as the
name of the output-limit field, where reasoning text appears, or whether the
host can count tokens. A profile records those quirks in one place, so the
adapter itself stays the same for vLLM, llama.cpp, Ollama, OpenAI,
OpenRouter, Gemini and any other compatible host.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Profile:
    name: str
    max_tokens_param: str = "max_tokens"
    auth_header: str = "authorization"
    auth_scheme: str = "Bearer"
    tokenize_path: str | None = None
    health_path: str | None = None
    metrics: bool = False
    sends_cache_key: bool = False
    stream_usage: bool = True
    cost_field: str | None = None
    extra_headers: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    accepts_seed: bool = True
    accepts_logprobs: bool = True
    cache_control_parts: bool = False
    # OpenAI's strict structured output needs every object closed and every property required.
    strict_schemas: bool = False


PROFILES: dict[str, Profile] = {
    "vllm": Profile(name="vllm", tokenize_path="/tokenize", health_path="/health", metrics=True),
    "llamacpp": Profile(
        name="llamacpp", tokenize_path="/tokenize", health_path="/health", metrics=True
    ),
    "ollama": Profile(name="ollama", stream_usage=True, accepts_logprobs=False),
    "openai": Profile(
        name="openai",
        max_tokens_param="max_completion_tokens",
        sends_cache_key=True,
        strict_schemas=True,
    ),
    "openrouter": Profile(name="openrouter", cost_field="cost", cache_control_parts=True),
    "gemini_openai": Profile(name="gemini_openai", accepts_seed=True, accepts_logprobs=False),
    # MartLLM serves reasoning text and reports the request's own cost in `usage`.
    "martllm": Profile(name="martllm", cost_field="cost_usd"),
    "generic": Profile(name="generic"),
}


def get_profile(name: str | None) -> Profile:
    if name is None:
        return PROFILES["generic"]
    if name not in PROFILES:
        raise KeyError(
            f"unknown openai_compat profile {name!r}; known: {', '.join(sorted(PROFILES))}"
        )
    return PROFILES[name]


def base_root(base_url: str) -> str:
    """The server root for a `/v1` base URL, where vLLM serves `/health` and `/tokenize`."""
    trimmed = base_url.rstrip("/")
    return trimmed[: -len("/v1")] if trimmed.endswith("/v1") else trimmed
