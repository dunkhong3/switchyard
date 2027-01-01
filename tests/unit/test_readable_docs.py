"""The progress note stays one page that lists every milestone.

Each session used to add to it, so it had grown to eleven thousand words, and
nobody could see in it where the build stood.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ONE_PAGE = 8 * 1024


def test_the_progress_note_is_one_page() -> None:
    size = len((ROOT / "PROGRESS.md").read_bytes())
    assert size < ONE_PAGE, "move what is done to docs/history.md"


def test_the_progress_note_has_one_line_for_each_milestone_of_the_design() -> None:
    planned = re.findall(r"^### (M\d+)\.", (ROOT / "docs" / "DESIGN.md").read_text(), re.MULTILINE)
    listed = re.findall(r"^\| (M\d+) \|", (ROOT / "PROGRESS.md").read_text(), re.MULTILINE)
    assert planned
    assert listed == planned
