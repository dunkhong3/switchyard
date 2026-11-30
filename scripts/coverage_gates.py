"""Check the coverage gates from design section 20.9 against a coverage.json report.

The whole package needs 85% or more, and the money, budget, context-fitting
and translation code needs 95% branch coverage, because bugs there are silent
and expensive. A gated path that does not exist yet is reported and skipped,
so the gate starts biting in the milestone that adds the code.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

OVERALL_MIN = 85.0
BRANCH_MIN = 95.0
BRANCH_GATED = (
    "src/switchyard/cost/",
    "src/switchyard/governance/budgets.py",
    "src/switchyard/governance/reservations.py",
    "src/switchyard/context/fitter.py",
    "src/switchyard/providers/translate/",
)


def main(report_path: str) -> int:
    report = json.loads(Path(report_path).read_text())
    failures: list[str] = []
    overall = float(report["totals"]["percent_covered"])
    print(f"overall coverage {overall:.1f}% (gate {OVERALL_MIN:.0f}%)")
    if overall < OVERALL_MIN:
        failures.append(f"overall coverage {overall:.1f}% is under {OVERALL_MIN:.0f}%")
    files: dict[str, dict[str, dict[str, int]]] = report["files"]
    for gate in BRANCH_GATED:
        matched = {
            name: data["summary"]
            for name, data in files.items()
            if name.replace("\\", "/").endswith(gate) or gate in name.replace("\\", "/")
        }
        if not matched:
            print(f"branch gate {gate} skipped, because no such code exists yet")
            continue
        branches = sum(s.get("num_branches", 0) for s in matched.values())
        covered = sum(s.get("covered_branches", 0) for s in matched.values())
        pct = 100.0 if branches == 0 else 100.0 * covered / branches
        print(f"branch coverage {pct:.1f}% for {gate} (gate {BRANCH_MIN:.0f}%)")
        if pct < BRANCH_MIN:
            failures.append(f"branch coverage {pct:.1f}% for {gate} is under {BRANCH_MIN:.0f}%")
    for failure in failures:
        print(f"coverage gate failed, {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "coverage.json"))
