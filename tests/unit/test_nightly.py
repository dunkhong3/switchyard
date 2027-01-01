"""Regression tests for the nightly run, which skipped a check and kept files that nobody reads.

GitHub skips every step after one that failed unless the step says otherwise.
The audit fails for as long as a flaw in a dependency has no released fix,
so for three nights nothing compared the gateway's overhead with its baseline.
The runs of that comparison were then uploaded every night, 106 to 136 MB of
them, although only a night whose comparison failed has a use for them.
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


def test_the_overhead_runs_are_kept_only_when_their_check_failed() -> None:
    steps = yaml.safe_load(NIGHTLY.read_text())["jobs"]["nightly"]["steps"]
    (check,) = [step for step in steps if "scripts/overhead.sh" in step.get("run", "")]
    (upload,) = [step for step in steps if step.get("uses", "").startswith("actions/upload")]
    assert steps.index(upload) > steps.index(check)
    assert "failure()" in upload["if"]
    assert f"steps.{check['id']}.outcome == 'failure'" in upload["if"]
    assert upload["with"]["retention-days"] == 7
