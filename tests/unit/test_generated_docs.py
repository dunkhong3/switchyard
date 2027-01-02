"""The generated docs match their templates and state no number by hand (M20, ADR 0031)."""

from __future__ import annotations

import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from switchyard.api.controls import HEADER_FIELDS, merge_header_controls
from switchyard.api.feedback_routes import FeedbackBody
from switchyard.bench import docgen
from switchyard.bench.facts import hand_typed
from switchyard.bench.publish import readme_block
from switchyard.core.config_load import parse_config, resolve_app
from switchyard.providers.translate.openai_chat import parse_request

ROOT = Path(__file__).resolve().parents[2]
README_LIMIT = 8 * 1024
LINK = re.compile(r"\]\(([^)\s]+)\)")
NAMED_FILE = re.compile(r"`((?:docs|scripts|config|catalog|src|deploy|datasets)/[^`\s<>*]+)`")


def ignored(path: str) -> bool:
    done = subprocess.run(
        ["git", "-C", str(ROOT), "check-ignore", "-q", path], check=False, capture_output=True
    )
    return done.returncode == 0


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
        # A git-ignored path, such as the config that `switchyard config init` writes, exists
        # only on a machine that made it, so only the paths a checkout holds are checked.
        if not ignored(named):
            assert (ROOT / named.rstrip("/")).exists(), named


def test_the_config_and_the_calls_that_the_readme_shows_are_ones_the_gateway_takes() -> None:
    blocks = re.findall(r"```(\w+)\n(.*?)```", (ROOT / "README.md").read_text(), re.S)
    [shown] = [yaml.safe_load(text) for kind, text in blocks if kind == "yaml"]
    assert shown == {"apps": {"default": {"explore": True}}}
    # The line takes the place of one that a written config already has, and every app without a
    # line of its own then explores.
    example = yaml.safe_load((ROOT / "config" / "switchyard.example.yaml").read_text())
    assert example["apps"]["default"]["explore"] is False
    example["apps"]["default"].update(shown["apps"]["default"])
    assert resolve_app(parse_config(example, env={}), "trading").explore
    asks, labels = [text for kind, text in blocks if kind == "bash" and "curl" in text]
    assert "/v1/chat/completions" in asks
    [body] = re.findall(r"-d '(\{.*?\})'", asks)
    at = datetime(2027, 1, 2, tzinfo=UTC)
    asked = parse_request(json.loads(body), request_id="r", received_at=at, app="default")
    headers = dict(re.findall(r'-H "(x-[\w-]+): ([^"]+)"', asks))
    assert headers.keys() <= HEADER_FIELDS.keys()
    controls = merge_header_controls(asked.controls, headers)
    assert (controls.session_id, controls.role) == ("order-42", "planner")
    assert "/v1/feedback" in labels
    [body] = re.findall(r"-d '(\{.*?\})'", labels)
    assert FeedbackBody.model_validate_json(body).label == "accept"


def test_a_path_that_git_ignores_is_not_required_to_exist() -> None:
    # Regression: the README names the config that `switchyard config init` writes, which git
    # ignores, so the check passed on a configured laptop and failed in CI.
    assert ignored("config/switchyard.yaml")
    assert not ignored("config/switchyard.example.yaml")


def test_a_rerun_in_another_folder_never_replaces_the_published_run(tmp_path: Path) -> None:
    # Regression: the block took the last summary of each experiment in sorted order, so a
    # rerun of three of E7's arms in `e7-openai-tools` replaced E7's published table.
    published = json.loads((ROOT / "docs" / "results" / "e7" / "summary.json").read_text())
    rerun = {**published, "run_id": "20991231T000000Z"}
    for folder, summary in (("e7", published), ("e7-rerun", rerun)):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "summary.json").write_text(json.dumps(summary))
    block = readme_block(tmp_path)
    # The rerun comes after the published run, named by the folder that keeps it.
    assert block.index(published["run_id"]) < block.index("20991231T000000Z")
    assert "kept in `docs/results/e7-rerun/`" in block
    (tmp_path / "e7" / "summary.json").unlink()
    assert "20991231T000000Z" in readme_block(tmp_path)


@pytest.mark.parametrize("version", ["v1.0.0", "v1.1.0", "v1.2.0", "v1.2.1", "v1.3.0"])
def test_the_release_notes_say_what_it_is_what_we_measured_what_failed_and_how_to_run_it(
    version: str,
) -> None:
    text = (ROOT / "docs" / "release-notes" / f"{version}.md").read_text()
    for heading in ("## What we measured", "## What did not work", "## How to run it"):
        assert heading in text
    assert text.splitlines()[1].startswith(f"# Switchyard `{version}`")
    assert "make setup" in text
    assert "{{" not in text
