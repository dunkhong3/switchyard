"""The README's results block matches docs/results, the CI check of design section 15.2."""

from __future__ import annotations

import json
from pathlib import Path

from switchyard.bench.publish import BEGIN, END, readme_block

ROOT = Path(__file__).resolve().parents[2]


def test_the_readme_results_block_is_generated_from_docs_results() -> None:
    text = (ROOT / "README.md").read_text()
    block = text.split(BEGIN, 1)[1].split(END, 1)[0]
    assert block == "\n" + readme_block(ROOT / "docs" / "results"), (
        "run `switchyard report readme` after publishing results"
    )


def test_a_rerun_in_another_folder_never_replaces_the_published_run(tmp_path: Path) -> None:
    # Regression: the block took the last summary of each experiment in sorted order, so a
    # rerun of three of E7's arms in `e7-openai-tools` replaced E7's published table.
    published = json.loads((ROOT / "docs" / "results" / "e7" / "summary.json").read_text())
    rerun = {**published, "run_id": "20991231T000000Z"}
    for folder, summary in (("e7", published), ("e7-rerun", rerun)):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "summary.json").write_text(json.dumps(summary))
    block = readme_block(tmp_path)
    assert published["run_id"] in block
    assert "20991231T000000Z" not in block
    (tmp_path / "e7" / "summary.json").unlink()
    assert "20991231T000000Z" in readme_block(tmp_path)
