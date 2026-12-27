"""The recording of the demo that opens the README shows what `scripts/demo.sh` prints today.

`make demo-svg` records it by hand, so nothing renders it again when the
demo changes, and it went on showing the old default policy after a config
had a new one.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def recorded() -> str:
    svg = (ROOT / "docs" / "assets" / "demo.svg").read_text(encoding="utf-8")
    return html.unescape(re.sub(r"<[^>]+>", "", svg)).replace("\xa0", " ")


def test_the_recording_shows_every_step_of_the_demo() -> None:
    script = (ROOT / "scripts" / "demo.sh").read_text(encoding="utf-8")
    steps = re.findall(r'^step "(.+)"$', script, re.MULTILINE)
    assert len(steps) > 3
    shown = recorded()
    # A title may hold a variable of the script, so we look for the words around it.
    parts = [part for step in steps for part in re.split(r"\$\{\w+\}", step)]
    assert [part for part in parts if part not in shown] == []


def test_the_recording_routes_under_the_default_policy_of_the_example_config() -> None:
    example = ROOT / "config" / "switchyard.example.yaml"
    policy = yaml.safe_load(example.read_text(encoding="utf-8"))["apps"]["default"]["policy"]
    assert f"Policy {policy}@" in recorded()
