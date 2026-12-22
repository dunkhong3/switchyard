"""The package, its lock file and the release notes name one version (ADR 0041)."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import switchyard

ROOT = Path(__file__).resolve().parents[2]


def toml(name: str) -> dict[str, Any]:
    return tomllib.loads((ROOT / name).read_text(encoding="utf-8"))


def test_the_package_and_its_lock_file_agree_on_the_version() -> None:
    assert toml("pyproject.toml")["project"]["version"] == switchyard.__version__
    locked = [p["version"] for p in toml("uv.lock")["package"] if p["name"] == "switchyard"]
    assert locked == [switchyard.__version__]


def test_the_version_has_release_notes_and_their_title_names_it() -> None:
    name = f"v{switchyard.__version__}"
    notes = (ROOT / "docs" / "release-notes" / f"{name}.md").read_text(encoding="utf-8")
    assert f"# Switchyard `{name}`" in notes
    assert (ROOT / "docs" / "templates" / f"release-notes-{name}.md").exists()
