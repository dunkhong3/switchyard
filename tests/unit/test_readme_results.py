"""The README's results block matches docs/results, the CI check of design section 15.2."""

from __future__ import annotations

from pathlib import Path

from switchyard.bench.publish import BEGIN, END, readme_block

ROOT = Path(__file__).resolve().parents[2]


def test_the_readme_results_block_is_generated_from_docs_results() -> None:
    text = (ROOT / "README.md").read_text()
    block = text.split(BEGIN, 1)[1].split(END, 1)[0]
    assert block == "\n" + readme_block(ROOT / "docs" / "results"), (
        "run `switchyard report readme` after publishing results"
    )
