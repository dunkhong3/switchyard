"""`make reproduce`, which runs every published experiment again where this machine can (M18).

Each experiment in `docs/results/` keeps the command that made it in its
manifest, so reproducing it means running that command again and setting
the new summary beside the published one. A simulation is seeded, so E8 must
come back identical, a latency measurement varies with the machine and its
load, so E1 agrees when its added median at a concurrency of one is within a
factor of two of the published one, the parity check of M27 must count the
same requests the same way, because what the gateway sends a fake does not
depend on the machine, and a dry run agrees when its pipeline still runs
through. A command that named a temporary config, which
publishing writes as '<tmp>', runs with a config of fast fakes written for
the purpose, and one that named a local result that is not here uses the
published copy instead. Paid runs, such as the router bootstrap, are left
out, because reproducing them would spend money, and so is a run published
under a name of its own beside its experiment's current run, such as E1 from
before a change, because the current code cannot make it again, and the
report says why for each.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

DOCS = Path("docs/results")
EXAMPLE = Path("config/switchyard.example.yaml")
FAST_PROFILE = Path("tests/fixtures/fake_profiles/fast.yaml")
DONE = re.compile(r"(\S+) run (\S+) is (\S+), in (\S+)")
LATENCY_FACTOR = 2.0


@dataclass
class Outcome:
    experiment: str
    published: str
    status: str
    agrees: bool | None
    detail: str


def fake_config(folder: Path) -> Path:
    """The example config with fast fakes, a ledger of its own and the hashing embedder."""
    raw = yaml.safe_load(EXAMPLE.read_text())
    for provider in raw["providers"]:
        if provider.get("kind") == "fake":
            provider["profile_file"] = str(FAST_PROFILE)
    raw["storage"]["db_url"] = f"sqlite+aiosqlite:///{folder / 'reproduce.db'}"
    raw["storage"]["nightly"] = {"enabled": False}
    raw["router"]["embedder"]["model"] = "hash"
    raw["router"]["artifacts_dir"] = str(folder / "artifacts")
    raw["telemetry"]["logging"] = {"level": "warning", "file": None}
    raw["evals"]["judge_audit_rate"] = 0.0
    path = folder / "config.yaml"
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def command(manifest: dict[str, Any], config: Path, docs: Path = DOCS) -> list[str]:
    """The manifest's command, with a temporary config and missing local results replaced."""
    argv = [str(a) for a in manifest["argv"][1:]]
    out: list[str] = []
    for arg in argv:
        if arg == "<tmp>":
            out.append(str(config))
        elif arg.startswith("results/") and arg.endswith("summary.json") and not Path(arg).exists():
            experiment = arg.split("/")[1]
            out.append(str(docs / experiment / "summary.json"))
        else:
            out.append(arg)
    return out


def _headline(summary: dict[str, Any], config: str) -> float | None:
    for point in summary["metrics"].get("points", []):
        if point["config"] == config and point["concurrency"] == 1 and point.get("added_p50_ms"):
            return float(point["added_p50_ms"]["median"])
    return None


def compare(experiment: str, published: dict[str, Any], new: dict[str, Any]) -> tuple[bool, str]:
    if published["status"] == "simulated":
        same = json.dumps(published["metrics"], sort_keys=True) == json.dumps(
            new["metrics"], sort_keys=True
        )
        return same, "identical" if same else "the simulation came back different"
    if published["status"] == "measured" and experiment == "parity":
        # What the gateway sends a fake does not depend on the machine, so the counts repeat.
        same = json.dumps(published["metrics"], sort_keys=True) == json.dumps(
            new["metrics"], sort_keys=True
        )
        identical = f"{new['metrics']['identical']} of {new['metrics']['requests']} requests"
        return same, f"{identical} the same routed and pinned" if same else "the counts changed"
    if published["status"] == "measured" and experiment == "e1":
        parts: list[str] = []
        agrees = True
        for config in ("pinned", "routed"):
            before, after = _headline(published, config), _headline(new, config)
            if before is None or after is None:
                return False, f"no {config} point at a concurrency of 1"
            agrees &= 1 / LATENCY_FACTOR <= after / before <= LATENCY_FACTOR
            parts.append(f"{config} {before:.2f} ms then {after:.2f} ms")
        return agrees, ", ".join(parts)
    same = new["status"] == published["status"]
    return same, f"the dry run {'still passes' if same else 'did not finish as one'}"


def reproduce(
    only: list[str] | None = None,
    docs: Path = DOCS,
    work: Path = Path("results/reproduce"),
) -> list[Outcome]:
    config = fake_config(work)
    outcomes: list[Outcome] = []
    for folder in sorted(p for p in docs.iterdir() if (p / "manifest.json").exists()):
        experiment = folder.name
        if only and experiment not in only:
            continue
        manifest = json.loads((folder / "manifest.json").read_text())
        published = json.loads((folder / "summary.json").read_text())
        settings = manifest.get("settings", {})
        if settings.get("paid") == "true" or experiment == "bootstrap":
            outcomes.append(
                Outcome(experiment, published["status"], "skipped", None, "it spends money")
            )
            continue
        if settings.get("captured"):
            why = "it replays the traffic that this machine captured"
            outcomes.append(Outcome(experiment, published["status"], "skipped", None, why))
            continue
        kept_as = manifest.get("experiment", experiment)
        if kept_as != experiment:
            why = f"it keeps a run of {kept_as} beside the current one, which this code cannot make"
            outcomes.append(Outcome(experiment, published["status"], "skipped", None, why))
            continue
        argv = command(manifest, config, docs)
        done = subprocess.run(
            [sys.executable, "-m", "switchyard.cli.main", *argv],
            capture_output=True,
            text=True,
            check=False,
        )
        found = DONE.search(done.stdout)
        if done.returncode != 0 or found is None:
            tail = (done.stderr or done.stdout).strip().splitlines()[-1:] or ["no output"]
            outcomes.append(Outcome(experiment, published["status"], "failed", False, tail[0]))
            continue
        new = json.loads((Path(found.group(4)) / "summary.json").read_text())
        agrees, detail = compare(experiment, published, new)
        outcomes.append(Outcome(experiment, published["status"], new["status"], agrees, detail))
    work.mkdir(parents=True, exist_ok=True)
    (work / "outcomes.json").write_text(json.dumps([asdict(o) for o in outcomes], indent=2))
    return outcomes
