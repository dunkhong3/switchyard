"""The generated docs match their templates and state no number by hand (M20, ADR 0031)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from switchyard.bench import docgen
from switchyard.bench.facts import hand_typed
from switchyard.bench.publish import readme_block

ROOT = Path(__file__).resolve().parents[2]
README_LIMIT = 12 * 1024
LINK = re.compile(r"\]\(([^)\s]+)\)")
NAMED_FILE = re.compile(r"`((?:docs|scripts|config|catalog|src|deploy|datasets)/[^`\s<>*]+)`")


def test_every_generated_doc_matches_its_template() -> None:
    stale = docgen.render_all(ROOT, check=True)
    assert not stale, f"run `switchyard report docs`, because these differ: {stale}"


def test_no_template_states_a_number_by_hand() -> None:
    templates = sorted((ROOT / "docs" / "templates").glob("*.md"))
    assert templates
    for template in templates:
        assert hand_typed(template.read_text()) == [], template.name


def test_the_readme_is_short_and_everything_it_links_or_names_exists() -> None:
    text = (ROOT / "README.md").read_text()
    assert len(text.encode()) < README_LIMIT
    for target in LINK.findall(text):
        if not target.startswith(("http://", "https://", "#")):
            assert (ROOT / target.split("#", 1)[0]).exists(), target
    for named in NAMED_FILE.findall(text):
        assert (ROOT / named.rstrip("/")).exists(), named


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
