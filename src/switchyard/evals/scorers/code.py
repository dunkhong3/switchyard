"""Code tests, run only inside the Docker sandbox of `execution/sandbox.py` (design section 16.4).

Without Docker the item is skipped with that reason, and nothing falls back
to running on the host.
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from typing import Any

from switchyard.evals.scorers import Answer, scorer
from switchyard.evals.suites import Item
from switchyard.execution.sandbox import (
    IMAGE,
    WALL_S,
    docker_missing,
    extract_code,
    run_in_sandbox,
    sandbox_command,
)

__all__ = [
    "IMAGE",
    "code_tests",
    "docker_missing",
    "extract_code",
    "run_in_sandbox",
    "sandbox_command",
    "shutil",
]


@scorer("code_tests")
def code_tests(answer: Answer, item: Item, spec: Mapping[str, Any]) -> dict[str, Any]:
    missing = docker_missing()
    if missing is not None:
        return {"skipped": missing, "score": 0, "passed": False}
    code = extract_code(answer.text)
    program = (
        "import signal\n"
        f"signal.alarm({WALL_S})\n"
        f"{item.meta.get('prompt', '') if 'def ' not in code else ''}\n"
        f"{code}\n\n{item.meta['test']}\n"
    )
    passed, tail = run_in_sandbox(program, image=str(spec.get("image", IMAGE)))
    return {"passed": passed, "score": int(passed), "output": tail}
