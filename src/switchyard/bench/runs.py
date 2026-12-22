"""Where a benchmark run keeps what it measured and everything needed to trust it (design section 15.2).

Every run writes `results/<experiment>/<run_id>/`, which holds a manifest
with the command, the config hash, the git commit and whether the tree had
uncommitted changes, the environment, the times and the seeds, whose first part
is written when the run starts, with the status 'unfinished', then the raw
measurements as JSON Lines, a `summary.json` with the metrics and their
spread, and plots. The environment capture names the CPU, memory, operating
system, Python version, and the GPU, its driver, CUDA and vLLM versions when
there are any, so a number never travels without its hardware. A run that
could not measure something says so in its status, which is 'measured',
'simulated' for a run of the simulator, 'dry_run' for a pipeline run
against the fake server, or 'not_measured'.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

Status = Literal["measured", "simulated", "dry_run", "not_measured"]
REQUIRED_MANIFEST = (
    "experiment",
    "run_id",
    "command",
    "git",
    "environment",
    "started_at",
    "finished_at",
    "status",
)


def _run(argv: list[str]) -> str | None:
    if shutil.which(argv[0]) is None:
        return None
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def cpu_name() -> str:
    if sys.platform == "darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def ram_bytes() -> int | None:
    if sys.platform == "darwin":
        out = _run(["sysctl", "-n", "hw.memsize"])
        return int(out) if out and out.isdigit() else None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    return None


def gpus() -> list[dict[str, str]]:
    """NVIDIA GPUs as `nvidia-smi` reports them, which is none on a machine without the driver."""
    out = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    rows: list[dict[str, str]] = []
    for line in (out or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4:
            rows.append(
                dict(zip(("name", "driver", "memory_mib", "temperature_c"), parts, strict=True))
            )
    return rows


def environment() -> dict[str, Any]:
    gpu = gpus()
    ram = ram_bytes()
    cuda = _run(["nvcc", "--version"])
    vllm = _run(["vllm", "--version"])
    llama = _run(["llama-server", "--version"])
    label = f"{cpu_name()}, {os.cpu_count()} cores, {ram / 2**30:.0f} GiB" if ram else cpu_name()
    label += f", {gpu[0]['name']}" if gpu else ", no NVIDIA GPU"
    return {
        "hardware": label,
        "cpu": cpu_name(),
        "cpu_count": os.cpu_count(),
        "ram_bytes": ram,
        "os": platform.platform(),
        "python": platform.python_version(),
        "gpus": gpu,
        "cuda": cuda.splitlines()[-1] if cuda else None,
        "vllm": vllm,
        "llama_cpp": llama.splitlines()[0] if llama else None,
    }


def git_state(root: Path = Path(".")) -> dict[str, Any]:
    sha = _run(["git", "-C", str(root), "rev-parse", "HEAD"])
    status = _run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=normal"])
    return {"sha": sha, "dirty": bool(status) if status is not None else None}


def new_run_id(now: datetime | None = None) -> str:
    return (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class Run:
    """One benchmark run's folder, written as the run goes and finished with its summary."""

    experiment: str
    root: Path = Path("results")
    run_id: str = field(default_factory=new_run_id)
    settings: dict[str, Any] = field(default_factory=lambda: dict[str, Any]())
    seeds: dict[str, int] = field(default_factory=lambda: dict[str, int]())
    config_hash: str | None = None
    started_at: str = field(default_factory=_now)
    git: dict[str, Any] = field(default_factory=git_state)
    notes: list[str] = field(default_factory=lambda: list[str]())

    @property
    def folder(self) -> Path:
        return self.root / self.experiment / self.run_id

    def __post_init__(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        # A run that is killed never reaches `finish`, and its raw rows are worth something
        # only beside how they were made, so the manifest is there from the start.
        self._write_manifest({**self._known(), "status": "unfinished"})

    def _known(self) -> dict[str, Any]:
        """The part of the manifest that is settled before anything is measured."""
        return {
            "experiment": self.experiment,
            "run_id": self.run_id,
            "command": " ".join(sys.argv),
            "argv": sys.argv,
            "config_hash": self.config_hash,
            "git": self.git,
            "started_at": self.started_at,
            "seeds": self.seeds,
            "settings": self.settings,
            "notes": self.notes,
        }

    def _write_manifest(self, manifest: dict[str, Any]) -> None:
        (self.folder / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )

    def raw(self, rows: list[dict[str, Any]], name: str = "raw.jsonl") -> Path:
        path = self.folder / name
        with path.open("a") as f:
            for row in rows:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        return path

    def finish(
        self, status: Status, metrics: dict[str, Any], *, environment_: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        env = environment_ if environment_ is not None else environment()
        manifest = {
            **self._known(),
            "environment": env,
            "finished_at": _now(),
            "status": status,
        }
        summary = {
            "experiment": self.experiment,
            "run_id": self.run_id,
            "status": status,
            "hardware": env["hardware"],
            "git_sha": self.git.get("sha"),
            "finished_at": manifest["finished_at"],
            "metrics": metrics,
            "notes": self.notes,
        }
        self._write_manifest(manifest)
        (self.folder / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
        return summary


def missing_from_manifest(manifest: dict[str, Any]) -> list[str]:
    """Fields a publishable manifest needs and this one lacks."""
    out = [k for k in REQUIRED_MANIFEST if manifest.get(k) in (None, "", [])]
    git = manifest.get("git") or {}
    if not git.get("sha"):
        out.append("git.sha")
    if git.get("dirty") is None:
        out.append("git.dirty")
    if not (manifest.get("environment") or {}).get("hardware"):
        out.append("environment.hardware")
    return out
