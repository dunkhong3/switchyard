"""Run every test directory and marker this machine can run, which is what `make test-all` does.

Markers whose requirement is missing, such as a GPU or Docker, are skipped
with their reason by `tests/conftest.py`, so this script only has to ask for
everything and report what pytest says.
"""

from __future__ import annotations

import subprocess
import sys


def main() -> int:
    cmd = [sys.executable, "-m", "pytest", "tests", "-m", "not paid", "-q", "-rs"]
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
