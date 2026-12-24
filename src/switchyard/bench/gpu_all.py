"""`make gpu-all`, the whole GPU run in one command once a machine with an NVIDIA GPU exists (M26).

The steps run in order. The preflight checks that
`nvidia-smi` sees a GPU and that the deploy profile exists. The setup puts vLLM at the
version whose flags the launcher checks into its own environment under `var/vllm/`, builds
llama.cpp at a pinned release with CUDA under `var/llama.cpp/`, unless either is already on
the path, and puts torch, transformers, PEFT and TRL at the versions this project locks into
an environment of their own under `var/train/`, for the fine-tune, so nothing is installed
outside this folder. Then E2, E3 and E4 measure local serving, quantization and speculative
decoding, E9 finds where serving the model ourselves costs less than the hosted equivalent
from E2's numbers, the specialist of M17 is trained, served and compared with its base
(M29), and every run is published before the docs are generated again.
`docs/gpu-runbook.md` gives the same steps by hand. A preflight or a setup that fails stops
the run, because nothing after it could work, but an experiment that fails does not stop the
others, because a GPU is paid for by the hour and only E9 needs another one's result, so what
was measured is still published and the command ends with an error that names what failed.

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

from switchyard.bench.quantization import FORMS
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
    "transformers==5.27.1",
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
    forms: Path = FORMS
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
    say: Callable[[StepResult], None] = lambda _: None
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

    def _has(self, program: str) -> bool:
        """Whether a program is on the path or in the folder where an earlier setup put it."""
        ours = (VLLM_ENV / "bin", LLAMACPP_DIR / "build" / "bin", TRAIN_ENV / "bin")
        return self.which(program) is not None or any((d / program).exists() for d in ours)

    def preflight(self) -> StepResult:
        """Find out at once what would otherwise stop the setup halfway, or keep a run of many
        hours from being published at its end."""
        if self.settings.dry_run:
            return StepResult("preflight", "skipped", detail="a dry run needs no GPU")
        needed = ["nvidia-smi", "git"]
        if self.settings.setup:
            needed += ["uv"] if self._has("llama-server") else ["uv", "cmake"]
        if missing := [name for name in needed if self.which(name) is None]:
            detail = f"{', '.join(missing)} {'is' if len(missing) == 1 else 'are'} not on the path"
            return StepResult("preflight", "failed", detail=detail)
        tree = self.run(["git", "status", "--porcelain", "--untracked-files=normal"], self.env)
        if tree.returncode != 0:
            return StepResult("preflight", "failed", detail="this folder is not a git checkout")
        if changed := tree.stdout.strip().splitlines():
            detail = (
                f"the tree has uncommitted changes, such as {changed[0].split()[-1]}, and a run "
                "made on them cannot be published, so commit them first"
            )
            return StepResult("preflight", "failed", detail=detail)
        query = ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
        found = self._shell("preflight", [query])
        if found.status == "ok":
            launcher.find_profile(self.settings.profile)
        return found

    def setup(self) -> StepResult:
        """Install what is missing, going on from where an earlier setup stopped."""
        if self.settings.dry_run or not self.settings.setup:
            why = "a dry run installs nothing" if self.settings.dry_run else "--no-setup"
            return StepResult("setup", "skipped", detail=why)
        commands: list[list[str]] = []
        if not self._has("vllm"):
            commands += _environment(VLLM_ENV, f"vllm=={VLLM_VERSION}")
        if not self._has("llama-server"):
            build = str(LLAMACPP_DIR / "build")
            clone = ["git", "clone", "--depth", "1", "--branch", LLAMACPP_TAG, LLAMACPP_REPO]
            commands += [
                *([] if (LLAMACPP_DIR / ".git").exists() else [[*clone, str(LLAMACPP_DIR)]]),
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
        # The packages arrive together, so accelerate's own program says that they are in.
        if not (TRAIN_ENV / "bin" / "accelerate").exists():
            commands += _environment(TRAIN_ENV, *TRAIN_PACKAGES)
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
        cost = ["--usd-per-hour", str(s.usd_per_hour)]
        return [
            ("e2", ["bench", "serve", s.profile, *role, *cost, *root]),
            ("e3", ["bench", "quantization", str(s.forms), *cost, *root]),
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
        """Run every step in order and publish what was measured, whatever else failed."""
        for step in (self.preflight, self.setup):
            if not self._keep(step()):
                return self.results
        folders: dict[str, str] = {}

        def measure(name: str, args: Sequence[str]) -> None:
            found = self._switchyard(name, args)
            if self._keep(found) and found.folder:
                folders[name] = found.folder

        for name, args in self.experiments():
            measure(name, args)
        if "e2" in folders:
            measure("e9", self.breakeven(folders["e2"]))
        else:
            self._keep(StepResult("e9", "failed", detail="E2 left no summary for it to read"))
        measure("m17", self.specialist())
        if self.settings.dry_run:
            self._keep(StepResult("publish", "skipped", detail="a dry run publishes nothing"))
            self._keep(StepResult("docs", "skipped", detail="a dry run regenerates nothing"))
            return self.results
        for name, folder in folders.items():
            self._keep(self._switchyard(f"publish {name}", ["report", "publish", folder]))
        self._keep(self._switchyard("docs", ["report", "docs"]))
        return self.results

    def _keep(self, result: StepResult) -> bool:
        self.results.append(result)
        self.say(result)
        return result.status != "failed"


def _environment(folder: Path, *packages: str) -> list[list[str]]:
    """The commands that put packages into a Python environment of their own, which may be there
    already when an earlier setup stopped before it had installed them."""
    python = str(folder / "bin" / "python")
    return [
        ["uv", "venv", str(folder), "--python", "3.12", "--allow-existing"],
        ["uv", "pip", "install", "--python", python, *packages],
    ]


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
