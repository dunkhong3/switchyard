"""Regression test for the nightly run, whose failed audit kept the overhead check from running.

GitHub skips every step after one that failed unless the step says otherwise.
The audit fails for as long as a flaw in a dependency has no released fix,
so for three nights nothing compared the gateway's overhead with its baseline.
"""

from pathlib import Path

import yaml

NIGHTLY = Path(__file__).parents[2] / ".github" / "workflows" / "nightly.yml"


def test_no_nightly_check_waits_for_another_one_to_pass() -> None:
    steps = yaml.safe_load(NIGHTLY.read_text())["jobs"]["nightly"]["steps"]
    names = [step.get("name") for step in steps]
    checks = [step for step in steps[names.index("Set up") + 1 :] if "run" in step]
    assert len(checks) == 3
    for check in checks[1:]:
        condition = check.get("if", "success()")
        assert "!cancelled()" in condition, check["name"]
        assert "steps.setup.outcome == 'success'" in condition, check["name"]
