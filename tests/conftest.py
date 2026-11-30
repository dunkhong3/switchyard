"""Shared test setup, which fixes Hypothesis profiles, socket rules and requirement skips.

pytest-socket blocks every socket by default (design section 20.2), and tests
under `tests/integration`, `tests/conformance` and `tests/load` get loopback
only, which is all a gateway talking to a fake server needs. A test marked for
something this machine lacks, such as a GPU or Docker, is skipped with the
reason, so it never passes silently.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from functools import cache
from pathlib import Path

import pytest
from hypothesis import HealthCheck, settings

settings.register_profile("default", max_examples=100, deadline=None)
settings.register_profile(
    "ci", max_examples=500, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.register_profile(
    "nightly", max_examples=2000, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))

LOOPBACK_DIRS = ("integration", "conformance", "load", "e2e", "sim")
TESTS_ROOT = Path(__file__).parent


@cache
def _docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        result = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _missing_requirement(marker: str) -> str | None:
    if marker == "gpu" and shutil.which("nvidia-smi") is None:
        return "needs an NVIDIA GPU and nvidia-smi (H3)"
    if marker == "docker" and not _docker_available():
        return "needs a running Docker daemon (H4)"
    if marker == "llamacpp" and shutil.which("llama-server") is None:
        return "needs llama.cpp's llama-server on the PATH (H4)"
    if marker == "paid":
        return "tests never call paid APIs, by the owner's rule in CLAUDE.md"
    return None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        rel = Path(str(item.fspath)).resolve().relative_to(TESTS_ROOT.resolve())
        if (rel.parts and rel.parts[0] in LOOPBACK_DIRS) or item.get_closest_marker(
            "network_loopback"
        ):
            item.add_marker(pytest.mark.enable_socket)
            item.add_marker(pytest.mark.allow_hosts(["127.0.0.1", "::1"]))
        for marker in ("gpu", "docker", "llamacpp", "paid"):
            if item.get_closest_marker(marker):
                reason = _missing_requirement(marker)
                if reason:
                    item.add_marker(pytest.mark.skip(reason=reason))
