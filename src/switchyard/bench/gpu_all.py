"""`make gpu-all`, the whole GPU run in one command once a machine with an NVIDIA GPU exists (M26).

The steps run in order and the first that fails stops the rest. The preflight checks that
`nvidia-smi` sees a GPU and that the deploy profile exists. The setup puts vLLM at the
version whose flags the launcher checks into its own environment under `var/vllm/`, builds
llama.cpp at a pinned release with CUDA under `var/llama.cpp/`, unless either is already on
the path, and puts torch, transformers, PEFT and TRL at the versions this project locks into
an environment of their own under `var/train/`, for the fine-tune, so nothing is installed
outside this folder. Then E2, E3 and E4 measure local serving, quantization and speculative
decoding, E9 finds where serving the model ourselves costs less than the hosted equivalent
from E2's numbers, the specialist of M17 is trained, served and compared with its base
(M29), and every run is published before the docs are generated again.
`docs/gpu-runbook.md` gives the same steps by hand.

A dry run, which CI runs, sends E2, E3, E4, E9 and the specialist to the fake server with
short settings, sets up nothing, trains nothing, publishes nothing and regenerates nothing,
so it checks the whole pipeline in minutes and changes no published result. Each run writes what every step did, and how
long it took, to `results/gpu-all/<run>/steps.json`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from switchyard.bench.reproduce import DONE
from switchyard.local import launcher

VLLM_VERSION = launcher.PINNED_VLLM.removeprefix("v")
"""The vLLM the setup installs, the version whose saved flags the launcher checks."""

LLAMACPP_TAG = "b12110"
"""The llama.cpp release the setup builds, the build this project was developed against."""

LLAMACPP_REPO = "https://github.com/ggml-org/llama.cpp"
VLLM_ENV = Path("var/vllm")
LLAMACPP_DIR = Path("var/llama.cpp")
TRAIN_ENV = Path("var/train")
TRAIN_PACKAGES = (
    "torch==2.15.0",
    "transformers==5.24.1",
    "peft==0.22.0",
    "trl==1.20.0",
    "accelerate==1.16.0",
    "datasets==5.2.0",
)
"""The training environment's packages, at the versions `uv.lock` resolves for the `train`
extra, while PyPI's torch for Linux is the CUDA build that a GPU machine needs."""

Run = Callable[[Sequence[str], dict[str, str]], subprocess.CompletedProcess[str]]


@dataclass
class GpuSettings:
    profile: str = "gpu-24g"
    role: str | None = None
    usd_per_hour: float = 1.20
    hosted_model: str = "gpt-oss-20b, hosted"
    input_per_mtok: float = 0.05
    output_per_mtok: float = 0.20
    reference: str | None = None
    variants: str | None = None
    dry_run: bool = False
    setup: bool = True
    root: Path = Path("results")


@dataclass
class StepResult:
    name: str
    status: str
    seconds: float = 0.0
    folder: str | None = None
    detail: str = ""


@dataclass
class Pipeline:
    settings: GpuSettings
    run: Run = field(default_factory=lambda: _run)
    which: Callable[[str], str | None] = shutil.which
    results: list[StepResult] = field(default_factory=lambda: list[StepResult]())

    @property
    def path(self) -> str:
        """The search path, with the setup's own vLLM and llama.cpp first."""
        extra = [str(VLLM_ENV / "bin"), str(LLAMACPP_DIR / "build" / "bin")]
        return os.pathsep.join([*extra, os.environ.get("PATH", "")])

    @property
    def env(self) -> dict[str, str]:
        """The environment every step runs in. Its servers listen only on this machine, so
        they ask for no key, which the load generators of E2 and E4 would not send."""
        return {**os.environ, "PATH": self.path, "VLLM_API_KEY": ""}

    def _switchyard(self, name: str, args: Sequence[str]) -> StepResult:
        began = time.perf_counter()
        argv = [sys.executable, "-m", "switchyard.cli.main", *args]
        done = self.run(argv, self.env)
        seconds = time.perf_counter() - began
        found = DONE.search(done.stdout or "")
        if done.returncode != 0:
            tail = (done.stderr or done.stdout or "").strip().splitlines()[-1:] or ["no output"]
            return StepResult(name, "failed", seconds, detail=tail[0])
        return StepResult(name, "ok", seconds, found.group(4) if found else None)

    def _shell(self, name: str, commands: Sequence[Sequence[str]]) -> StepResult:
        began = time.perf_counter()
        for argv in commands:
            done = self.run(argv, self.env)
            if done.returncode != 0:
                tail = (done.stderr or done.stdout or "").strip().splitlines()[-1:] or [""]
                detail = f"{' '.join(argv)} failed: {tail[0]}"
                return StepResult(name, "failed", time.perf_counter() - began, detail=detail)
        return StepResult(name, "ok", time.perf_counter() - began)

    def preflight(self) -> StepResult:
        if self.settings.dry_run:
            return StepResult("preflight", "skipped", detail="a dry run needs no GPU")
        if self.which("nvidia-smi") is None:
            return StepResult("preflight", "failed", detail="nvidia-smi is not on the path")
        query = ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
        found = self._shell("preflight", [query])
        if found.status == "ok":
            launcher.find_profile(self.settings.profile)
        return found

    def setup(self) -> StepResult:
        if self.settings.dry_run or not self.settings.setup:
            why = "a dry run installs nothing" if self.settings.dry_run else "--no-setup"
            return StepResult("setup", "skipped", detail=why)
        commands: list[list[str]] = []
        if self.which("vllm") is None:
            python = str(VLLM_ENV / "bin" / "python")
            commands += [
                ["uv", "venv", str(VLLM_ENV), "--python", "3.12"],
                ["uv", "pip", "install", "--python", python, f"vllm=={VLLM_VERSION}"],
            ]
        if self.which("llama-server") is None:
            build = str(LLAMACPP_DIR / "build")
            commands += [
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "--branch",
                    LLAMACPP_TAG,
                    LLAMACPP_REPO,
                    str(LLAMACPP_DIR),
                ],
                ["cmake", "-S", str(LLAMACPP_DIR), "-B", build, "-DGGML_CUDA=ON"],
                [
                    "cmake",
                    "--build",
                    build,
                    "--config",
                    "Release",
                    "-j",
                    "--target",
                    "llama-server",
                ],
            ]
        if not (TRAIN_ENV / "bin" / "python").exists():
            python = str(TRAIN_ENV / "bin" / "python")
            commands += [
                ["uv", "venv", str(TRAIN_ENV), "--python", "3.12"],
                ["uv", "pip", "install", "--python", python, *TRAIN_PACKAGES],
            ]
        if not commands:
            return StepResult("setup", "ok", detail="vLLM, llama.cpp and the trainer are in place")
        return self._shell("setup", commands)

    def experiments(self) -> list[tuple[str, list[str]]]:
        """E2, E3 and E4 with their arguments, against the fakes and short in a dry run, whose
        settings the experiments shorten themselves, while E3 then reads only the suites that
        need no download."""
        s = self.settings
        root = ["--root", str(s.root)]
        if s.dry_run:
            return [
                ("e2", ["bench", "serve", "--dry-run", *root]),
                (
                    "e3",
                    [
                        "bench",
                        "quantization",
                        "--dry-run",
                        "--suites",
                        "smoke,extract_synth",
                        *root,
                    ],
                ),
                ("e4", ["bench", "speculative", "--dry-run", *root]),
            ]
        role = ["--role", s.role] if s.role else []
        variants = ["--reference", s.reference] if s.reference else []
        variants += ["--variants", s.variants] if s.variants else []
        return [
            (
                "e2",
                ["bench", "serve", s.profile, *role, "--usd-per-hour", str(s.usd_per_hour), *root],
            ),
            ("e3", ["bench", "quantization", *variants, *root]),
            ("e4", ["bench", "speculative", s.profile, *role, *root]),
        ]

    def breakeven(self, e2_folder: str) -> list[str]:
        s = self.settings
        return [
            "bench",
            "breakeven",
            str(Path(e2_folder) / "summary.json"),
            "--usd-per-hour",
            str(s.usd_per_hour),
            "--hosted-model",
            s.hosted_model,
            "--input-per-mtok",
            str(s.input_per_mtok),
            "--output-per-mtok",
            str(s.output_per_mtok),
            "--root",
            str(s.root),
        ]

    def specialist(self) -> list[str]:
        """The specialist of M17, trained on the profile's base and compared with it."""
        s = self.settings
        root = ["--root", str(s.root)]
        if s.dry_run:
            return ["bench", "specialist", "--dry-run", *root]
        cost = ["--usd-per-hour", str(s.usd_per_hour)]
        return ["bench", "specialist", "--profile", s.profile, *cost, *root]

    def go(self) -> list[StepResult]:
        """Run every step in order, stopping at the first that fails."""
        for step in (self.preflight, self.setup):
            if not self._keep(step()):
                return self.results
        folders: dict[str, str] = {}
        for name, args in self.experiments():
            found = self._switchyard(name, args)
            if not self._keep(found):
                return self.results
            if found.folder:
                folders[name] = found.folder
        if "e2" not in folders:
            self._keep(StepResult("e9", "failed", detail="E2 named no run folder"))
            return self.results
        found = self._switchyard("e9", self.breakeven(folders["e2"]))
        if not self._keep(found):
            return self.results
        if found.folder:
            folders["e9"] = found.folder
        found = self._switchyard("m17", self.specialist())
        if not self._keep(found):
            return self.results
        if found.folder:
            folders["m17"] = found.folder
        if self.settings.dry_run:
            self._keep(StepResult("publish", "skipped", detail="a dry run publishes nothing"))
            self._keep(StepResult("docs", "skipped", detail="a dry run regenerates nothing"))
            return self.results
        for name in ("e2", "e3", "e4", "e9", "m17"):
            if name in folders and not self._keep(
                self._switchyard(f"publish {name}", ["report", "publish", folders[name]])
            ):
                return self.results
        self._keep(self._switchyard("docs", ["report", "docs"]))
        return self.results

    def _keep(self, result: StepResult) -> bool:
        self.results.append(result)
        return result.status != "failed"


def _run(argv: Sequence[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(argv), capture_output=True, text=True, env=env, check=False)


def write_steps(results: Sequence[StepResult], root: Path, now: datetime | None = None) -> Path:
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    folder = root / "gpu-all" / stamp
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "steps.json"
    data: list[dict[str, Any]] = [asdict(r) for r in results]
    path.write_text(json.dumps(data, indent=2) + "\n")
    return path
