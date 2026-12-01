"""Virtual models and the built-in policies they map to (design sections 5.2 and 7.6).

`switchyard/economy`, `switchyard/quality` and `switchyard/private` use the
policies of the same name, `switchyard/auto` uses the app's default policy,
and a config may redefine any of these policies under `policies`.
"""

from __future__ import annotations

from collections.abc import Mapping

from switchyard.core.config import PolicyConfig

# Each virtual model names its policy, or None for the app's default, and the
# sensitivity it imposes, or None to keep the request's own.
VIRTUAL_MODELS: dict[str, tuple[str | None, str | None]] = {
    "switchyard/auto": (None, None),
    "switchyard/economy": ("economy", None),
    "switchyard/quality": ("quality", None),
    "switchyard/private": ("private", "private"),
}
BUILTIN_POLICIES: dict[str, PolicyConfig] = {
    "balanced": PolicyConfig(type="utility"),
    "economy": PolicyConfig(type="economy"),
    "quality": PolicyConfig(type="quality"),
    "private": PolicyConfig(type="utility", local_only=True),
}


def all_policies(configured: Mapping[str, PolicyConfig]) -> dict[str, PolicyConfig]:
    return {**BUILTIN_POLICIES, **configured}
