"""The GPU run in one command, its steps, its order and where it stops (M26)."""

from __future__ import annotations

import json
import subprocess
import tomllib
from collections.abc import Sequence
from pathlib import Path

import pytest

from switchyard.bench import gpu_all
from switchyard.bench.gpu_all import GpuSettings, Pipeline, StepResult

LOCK = Path(__file__).resolve().parents[3] / "uv.lock"


class Fake:
    """A runner that answers each command as an experiment would and records the commands."""

    def __init__(self, fail: str | None = None) -> None:
        self.calls: list[list[str]] = []
        self.keys: set[str | None] = set()
        self.fail = fail

    def __call__(
        self, argv: Sequence[str], env: dict[str, str]
    ) -> subprocess.CompletedProcess[str]:
        args = list(argv)
        self.calls.append(args)
        self.keys.add(env.get("VLLM_API_KEY"))
        words = args[3:] if args[1:3] == ["-m", "switchyard.cli.main"] else args
        name = {
            "serve": "e2",
            "quantization": "e3",
            "speculative": "e4",
            "breakeven": "e9",
            "specialist": "m17",
        }.get(words[1] if len(words) > 1 else "", "")
        if self.fail and (name == self.fail or words[0] == self.fail):
            return subprocess.CompletedProcess(args, 1, "", "it broke\n")
        out = f"{name} run 20261213T000000Z is dry_run, in results/{name}/20261213T000000Z\n"
        return subprocess.CompletedProcess(args, 0, out if name else "", "")


def experiment(call: list[str]) -> list[str]:
    return call[3:]


def test_a_dry_run_runs_every_experiment_and_installs_and_publishes_nothing() -> None:
    fake = Fake()
    results = Pipeline(GpuSettings(dry_run=True), run=fake).go()
    status = {r.name: r.status for r in results}
    assert status == {
        "preflight": "skipped",
        "setup": "skipped",
        "e2": "ok",
        "e3": "ok",
        "e4": "ok",
        "e9": "ok",
        "m17": "ok",
        "publish": "skipped",
        "docs": "skipped",
    }
    commands = [experiment(c) for c in fake.calls]
    assert [c[:2] for c in commands] == [
        ["bench", "serve"],
        ["bench", "quantization"],
        ["bench", "speculative"],
        ["bench", "breakeven"],
        ["bench", "specialist"],
    ]
    assert all("--dry-run" in c for c in [*commands[:3], commands[4]])
    # E3's dry run reads only the suites that need no download.
    assert commands[1][commands[1].index("--suites") + 1] == "smoke,extract_synth"
    # E9 reads the summary of the E2 run that the pipeline just made.
    assert commands[3][2] == str(Path("results/e2/20261213T000000Z") / "summary.json")
    assert next(r.folder for r in results if r.name == "m17") == "results/m17/20261213T000000Z"


def test_a_real_run_measures_the_profile_then_publishes_and_regenerates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A key for the owner's own vLLM would make the pipeline's servers ask for one, and the
    # load generators send none.
    monkeypatch.setenv("VLLM_API_KEY", "a-test-value")
    fake = Fake()
    settings = GpuSettings(profile="gpu-48g", role="medium", usd_per_hour=2.5)
    results = Pipeline(settings, run=fake, which=lambda name: f"/usr/bin/{name}").go()
    names = [r.name for r in results]
    assert names == [
        "preflight",
        "setup",
        "e2",
        "e3",
        "e4",
        "e9",
        "m17",
        "publish e2",
        "publish e3",
        "publish e4",
        "publish e9",
        "publish m17",
        "docs",
    ]
    serve = next(experiment(c) for c in fake.calls if "serve" in c)
    assert serve[:5] == ["bench", "serve", "gpu-48g", "--role", "medium"]
    assert serve[serve.index("--usd-per-hour") + 1] == "2.5"
    assert "--dry-run" not in serve
    # E3 names the forms it serves itself and no model that this machine would have to serve.
    quantization = next(experiment(c) for c in fake.calls if "quantization" in c)
    assert quantization[2] == "deploy/forms/gemma-4-e4b.yaml"
    assert quantization[quantization.index("--usd-per-hour") + 1] == "2.5"
    assert fake.keys == {""}
    specialist = next(experiment(c) for c in fake.calls if "specialist" in c)
    assert specialist[specialist.index("--profile") + 1] == "gpu-48g"
    assert specialist[specialist.index("--usd-per-hour") + 1] == "2.5"


def test_the_setup_installs_only_into_this_folder_what_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    fake = Fake()
    pipeline = Pipeline(GpuSettings(), run=fake, which=lambda name: None)
    assert pipeline.setup().status == "ok"
    joined = [" ".join(c) for c in fake.calls]
    assert f"uv pip install --python var/vllm/bin/python vllm=={gpu_all.VLLM_VERSION}" in joined
    assert any(c.startswith("git clone --depth 1 --branch b12110 ") for c in joined)
    assert any("-DGGML_CUDA=ON" in c for c in joined)
    trainer = next(c for c in joined if c.startswith("uv pip install --python var/train"))
    assert all(p in trainer for p in gpu_all.TRAIN_PACKAGES)
    assert not any(c.startswith(("sudo", "pip install")) for c in joined)


def test_the_training_environment_gets_the_versions_that_we_lock() -> None:
    packages = tomllib.loads(LOCK.read_text())["package"]
    locked = {f"{p['name']}=={p['version']}" for p in packages if "version" in p}
    assert set(gpu_all.TRAIN_PACKAGES) <= locked


def test_a_second_setup_goes_on_from_where_the_first_one_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: `uv venv` and `git clone` refuse a folder that is there, so after a setup that
    # had failed at llama.cpp, or had finished, `make gpu-all` could not be run again.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "var/llama.cpp/.git").mkdir(parents=True)
    programs = ["var/vllm/bin/vllm", "var/train/bin/python"]
    for program in programs:
        (tmp_path / program).parent.mkdir(parents=True)
        (tmp_path / program).touch()
    fake = Fake()
    assert Pipeline(GpuSettings(), run=fake, which=lambda name: None).setup().status == "ok"
    joined = [" ".join(c) for c in fake.calls]
    assert not any("vllm==" in c or c.startswith("git clone") for c in joined)
    assert [c.split()[0] for c in joined] == ["cmake", "cmake", "uv", "uv"]
    assert "uv venv var/train --python 3.12 --allow-existing" in joined
    for program in ("var/llama.cpp/build/bin/llama-server", "var/train/bin/accelerate"):
        (tmp_path / program).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / program).touch()
    again = Fake()
    done = Pipeline(GpuSettings(), run=again, which=lambda name: None).setup()
    assert (done.status, again.calls) == ("ok", [])


def test_the_preflight_stops_a_run_that_could_not_be_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: `report publish` refuses a run made on uncommitted changes, which the pipeline
    # said only after all of its hours on the GPU.
    monkeypatch.chdir(tmp_path)

    class Changed(Fake):
        def __call__(
            self, argv: Sequence[str], env: dict[str, str]
        ) -> subprocess.CompletedProcess[str]:
            done = super().__call__(argv, env)
            if list(argv[:2]) == ["git", "status"]:
                done.stdout = " M deploy/vllm/gpu-24g.yaml\n"
            return done

    fake = Changed()
    results = Pipeline(GpuSettings(), run=fake, which=lambda name: f"/usr/bin/{name}").go()
    assert [(r.name, r.status) for r in results] == [("preflight", "failed")]
    assert "such as deploy/vllm/gpu-24g.yaml" in results[0].detail
    assert "commit them first" in results[0].detail
    # What the setup needs is asked for before anything is installed.
    lacking = Pipeline(
        GpuSettings(), run=Fake(), which=lambda n: None if n in ("cmake", "llama-server") else n
    ).go()
    assert [(r.status, r.detail) for r in lacking] == [("failed", "cmake is not on the path")]


def test_a_failed_experiment_leaves_the_others_to_run_and_be_published() -> None:
    # Regression: the first failure stopped the run before anything was published, so an E3
    # that failed threw away hours of E2 on a rented GPU and never reached E4, E9 or M17.
    said: list[str] = []
    settings = GpuSettings(setup=False)
    pipeline = Pipeline(
        settings,
        run=Fake(fail="e3"),
        which=lambda name: f"/usr/bin/{name}",
        say=lambda step: said.append(step.name),
    )
    results = pipeline.go()
    status = {r.name: r.status for r in results}
    assert status.pop("e3") == "failed"
    assert status.pop("setup") == "skipped"
    assert set(status.values()) == {"ok"}
    published = [name for name in status if name.startswith("publish")]
    assert published == [f"publish {name}" for name in ("e2", "e4", "e9", "m17")]
    assert next(r.detail for r in results if r.name == "e3") == "it broke"
    # Each step is told as it finishes, because the whole run takes hours.
    assert said == [r.name for r in results]


def test_e9_fails_without_e2_and_a_missing_gpu_stops_the_run() -> None:
    results = Pipeline(GpuSettings(dry_run=True), run=Fake(fail="e2")).go()
    failed = {r.name: r.detail for r in results if r.status == "failed"}
    assert failed == {"e2": "it broke", "e9": "E2 left no summary for it to read"}
    assert next(r.status for r in results if r.name == "m17") == "ok"
    lacking = Pipeline(GpuSettings(), run=Fake(), which=lambda name: None).go()
    assert [(r.name, r.status) for r in lacking] == [("preflight", "failed")]


def test_every_step_is_written_down(tmp_path: Path) -> None:
    path = gpu_all.write_steps([StepResult("e2", "ok", 1.5, "results/e2/x")], tmp_path)
    assert json.loads(path.read_text()) == [
        {"name": "e2", "status": "ok", "seconds": 1.5, "folder": "results/e2/x", "detail": ""}
    ]


@pytest.mark.parametrize("target", ["gpu-all", "gpu-all-dry"])
def test_the_runbook_names_targets_the_makefile_has(target: str) -> None:
    root = Path(__file__).resolve().parents[3]
    assert f"\n{target}:" in (root / "Makefile").read_text()
    assert f"make {target}" in (root / "docs" / "gpu-runbook.md").read_text()
