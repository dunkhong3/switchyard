"""Regression test for `make test` in a fresh clone.

git does not track empty folders, so a test folder that has no tests yet
is missing from a fresh clone, and pytest fails when it is handed a path
that does not exist. The Makefile must therefore only pass folders that
exist.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_make_test_only_passes_folders_that_a_clone_has() -> None:
    makefile = (ROOT / "Makefile").read_text()
    match = re.search(r"^FAST_TESTS = (.+)$", makefile, re.M)
    assert match is not None
    value = match.group(1)
    if value.startswith("$(wildcard "):
        return
    for folder in value.split():
        tracked = subprocess.run(
            ["git", "ls-files", folder], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout
        assert tracked.strip(), f"{folder} has no tracked files, so a fresh clone lacks it"
