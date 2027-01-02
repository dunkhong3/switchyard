"""The docs that a newcomer reads stay readable, with short paragraphs and a progress note of one page.

Each change used to add a sentence to a paragraph that was already there, so
one paragraph of the guide had grown to a thousand words and the progress note
to eleven thousand.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = (
    "README.md",
    "PROGRESS.md",
    "docs/guide.md",
    "docs/writeup.md",
    "docs/HANDOFF.md",
    "docs/integration.md",
    "docs/architecture.md",
    "docs/walkthrough.md",
)
MOST_WORDS = 120
ONE_PAGE = 8 * 1024


def paragraphs(text: str) -> list[str]:
    """The prose between the blank lines of a Markdown file, without its code, tables and headings."""
    text = re.sub(r"^```.*?^```$", "", text, flags=re.DOTALL | re.MULTILINE)
    blocks = (block.strip() for block in re.split(r"\n\s*\n", text))
    return [block for block in blocks if block and not block.startswith(("#", "|", "<!--"))]


@pytest.mark.parametrize("name", DOCS)
def test_no_paragraph_is_too_long_to_read(name: str) -> None:
    found = paragraphs((ROOT / name).read_text())
    assert found
    too_long = [f"{len(p.split())} words: {p[:70]}" for p in found if len(p.split()) > MOST_WORDS]
    assert not too_long, f"split these paragraphs of {name}: {too_long}"


def test_only_prose_counts_as_a_paragraph() -> None:
    words = "word " * 200
    text = (
        f"# {words}\n\nOne.\nTwo.\n\n```bash\n{words}\n\n{words}\n```\n\n| {words} |\n\n{words}\n"
    )
    assert [len(p.split()) for p in paragraphs(text)] == [2, 200]


def test_the_progress_note_is_one_page() -> None:
    size = len((ROOT / "PROGRESS.md").read_bytes())
    assert size < ONE_PAGE, "move what is done to docs/history.md"


def test_the_progress_note_has_one_line_for_each_milestone_of_the_design() -> None:
    planned = re.findall(r"^### (M\d+)\.", (ROOT / "docs" / "DESIGN.md").read_text(), re.MULTILINE)
    listed = re.findall(r"^\| (M\d+) \|", (ROOT / "PROGRESS.md").read_text(), re.MULTILINE)
    assert planned
    assert listed == planned
