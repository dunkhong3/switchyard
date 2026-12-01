"""Code tests, run only inside a locked-down Docker container (design section 16.4).

Model-written code never runs on the host. It goes into a fresh
`python:3.12-slim` container through stdin, with no network, a read-only
root, a small temporary folder, 512 MB of memory, one CPU, 128 processes,
no capabilities and an unprivileged user, and each test file gets 10
seconds of wall time. Without Docker the item is skipped with that reason,
and nothing falls back to running on the host.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Mapping
from typing import Any

from switchyard.evals.scorers import Answer, scorer
from switchyard.evals.suites import Item

# The image is pinned by digest, which Docker Hub listed for python:3.12-slim
# on 2026-11-30, so the sandbox cannot change under us.
IMAGE = "python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016"
WALL_S = 10
_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


def docker_missing() -> str | None:
    """Why the sandbox cannot run here, or None when Docker answers."""
    if shutil.which("docker") is None:
        return "Docker is not installed"
    try:
        done = subprocess.run(["docker", "info"], capture_output=True, timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"Docker did not answer: {type(exc).__name__}"
    return None if done.returncode == 0 else "Docker is not running"


def extract_code(text: str) -> str:
    blocks = _FENCE.findall(text)
    return max(blocks, key=len) if blocks else text


def sandbox_command(image: str = IMAGE) -> list[str]:
    return [
        "docker",
        "run",
        "--rm",
        "-i",
        "--network",
        "none",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,size=64m",
        "--memory",
        "512m",
        "--cpus",
        "1",
        "--pids-limit",
        "128",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--user",
        "65534:65534",
        image,
        "python",
        "-",
    ]


def run_in_sandbox(program: str, *, image: str = IMAGE, wall_s: float = WALL_S) -> tuple[bool, str]:
    """Whether the program exits cleanly in the sandbox, with the tail of its output."""
    try:
        done = subprocess.run(
            sandbox_command(image),
            input=program.encode(),
            capture_output=True,
            timeout=wall_s + 20,  # the container's own start-up is not the test's time
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "timed out"
    tail = (done.stdout + done.stderr).decode(errors="replace")[-500:]
    return done.returncode == 0, tail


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
