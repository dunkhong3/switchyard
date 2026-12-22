"""The GPU experiments as they run on the GPU machine, with stand-ins for its programs (M26, M29).

A dry run gives each experiment the fake server in place of the one its deploy file names, so
a mistake in the real path would show only on the rented machine. Here `vllm`, `llama-server`
and the trainer are small programs that take the real command lines, and the first two answer
as the fake server, so everything but the models is real.
"""

from __future__ import annotations

import stat
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from switchyard.bench import quantization, serving, specialist
from switchyard.bench.gateway_bench import free_port
from switchyard.bench.served import gateway_config
from switchyard.local import launcher

ROOT = Path(__file__).resolve().parents[2]
SERVER = """
import os, sys, tempfile, yaml
from pathlib import Path

args = sys.argv[1:]


def opt(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default


if "--help=all" in args:
    print(Path({flags!r}).read_text())
    sys.exit(0)
if args[:2] == ["bench", "serve"]:
    sys.exit("ValueError: no such rate" if opt("--request-rate") == "5" else 0)
if "fp8_per_tensor" in args:
    sys.exit("ValueError: this form is not supported")
skills = {{opt("--served-model-name", opt("--alias")): 0.8}}
if "--lora-modules" in args:
    skills[opt("--lora-modules").split("=")[0]] = 1.0
models = {{
    name: {{"skills": {{"default": skill}}, "latency": {{"ttft_ms_base": 20, "tpot_ms": 4}}}}
    for name, skill in skills.items()
}}
profile = Path(tempfile.mkdtemp()) / "profile.yaml"
profile.write_text(yaml.safe_dump({{"models": models, "time_scale": 0.05}}))
argv = [sys.executable, "-m", "switchyard.cli.main", "fake-backend", "--profile", str(profile)]
os.execv(sys.executable, [*argv, "--host", opt("--host"), "--port", opt("--port")])
"""
TRAINER = """
import json, sys
from pathlib import Path

out = Path(sys.argv[sys.argv.index("--out") + 1])
(out / "adapter").mkdir(parents=True)
(out / "adapter" / "adapter_config.json").write_text("{}")
(out / "train.json").write_text(json.dumps({"rows": 1, "steps": 1, "seconds": 1.0}))
"""


def program(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def deploy_file(source: Path, target: Path) -> Path:
    """A copy of a deploy file whose servers listen where nothing else does."""
    raw: dict[str, Any] = yaml.safe_load(source.read_text())
    for server in [*raw["servers"].values(), *([raw["specialist"]] if "specialist" in raw else [])]:
        server["port"] = free_port()
    target.write_text(yaml.safe_dump(raw, sort_keys=False))
    return target


@pytest.fixture
def machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A machine with vLLM, llama.cpp and the trainer, and with no config of its own."""
    body = SERVER.format(flags=str(launcher.PINNED_FLAGS))
    for name in ("vllm", "llama-server"):
        program(tmp_path / "bin" / name, body)
    program(tmp_path / "train" / "bin" / "python", TRAINER)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"), prepend=":")
    monkeypatch.setenv("VLLM_API_KEY", "")
    monkeypatch.setattr(specialist, "TRAIN_ENV", tmp_path / "train")
    monkeypatch.setattr(launcher, "ADAPTERS_DIR", tmp_path / "adapters")
    monkeypatch.chdir(ROOT)

    # The stand-ins can answer well only when they see each item's gold answer.
    def sees_gold(make: Callable[..., Any]) -> Callable[..., Any]:
        return lambda *args, **kw: make(*args, **{**kw, "fake": True})

    monkeypatch.setattr(quantization, "gateway_config", sees_gold(gateway_config))
    monkeypatch.setattr(specialist, "gateway_config", sees_gold(gateway_config))
    return tmp_path


async def test_e3_serves_every_form_itself_and_leaves_out_one_that_does_not_start(
    machine: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: E3 read the machine's config and expected its models to be served already,
    # so on a fresh machine it failed, and `make gpu-all` stopped there after hours of E2.
    fetched: list[str] = []
    monkeypatch.setattr(launcher, "fetch_gguf", lambda server: fetched.append(server["gguf"]))
    settings = quantization.QuantizationSettings(
        forms=deploy_file(ROOT / quantization.FORMS, machine / "forms.yaml"),
        suites=("smoke",),
        usd_per_hour=3.6,
        start_timeout_s=60,
        root=machine / "results",
    )
    summary = await quantization.run_e3(settings)
    assert summary["status"] == "measured"
    m = summary["metrics"]
    model = "local/gemma-4-e4b"
    assert m["reference"] == f"{model}@bf16"
    shares = {s["model"]: s for s in m["shares"]}
    assert set(shares) == {f"{model}@{form}" for form in ("bf16", "w4a16", "q4_0")}
    assert all(s["n"] == 60 and s["acceptable"] > 0.5 for s in shares.values())
    assert {d["variant"] for d in m["differences"]} == {f"{model}@w4a16", f"{model}@q4_0"}
    assert set(m["errors"].values()) == {0}
    # A cent for ten seconds of the GPU, so a dollar buys a thousand seconds' worth of answers.
    for row in m["per_gpu_second"]:
        assert row["acceptable_per_usd"] == pytest.approx(1000 * row["acceptable_per_gpu_second"])
    assert fetched == ["gemma-4-E4B_q4_0-it.gguf"]
    # vLLM's own words say why the form is missing, in the summary and in its notes.
    (why,) = m["left_out"].values()
    assert "stopped before it was healthy" in why
    assert "this form is not supported" in why
    assert any(note.startswith(f"{model}@fp8 was left out") for note in summary["notes"])


async def test_a_form_whose_download_breaks_off_costs_e3_that_form_alone(
    machine: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: a connection that breaks raises the HTTP client's own error, which ended the
    # run at its last form and lost the ones it had measured.
    def broken(server: dict[str, Any]) -> None:
        raise httpx.ReadTimeout("the download timed out")

    monkeypatch.setattr(launcher, "fetch_gguf", broken)
    forms = deploy_file(ROOT / quantization.FORMS, machine / "forms.yaml")
    raw = yaml.safe_load(forms.read_text())
    del raw["servers"]["fp8"]
    forms.write_text(yaml.safe_dump(raw, sort_keys=False))
    summary = await quantization.run_e3(
        quantization.QuantizationSettings(
            forms=forms, suites=("smoke",), start_timeout_s=60, root=machine / "results"
        )
    )
    assert summary["status"] == "measured"
    model = "local/gemma-4-e4b"
    assert summary["metrics"]["left_out"] == {f"{model}@q4_0": "the download timed out"}
    assert [d["variant"] for d in summary["metrics"]["differences"]] == [f"{model}@w4a16"]


async def test_the_specialist_is_trained_compared_and_registered(machine: Path) -> None:
    catalog = machine / "models.yaml"
    catalog.write_text((ROOT / "catalog" / "models.yaml").read_text())
    settings = specialist.SpecialistSettings(
        profile=str(deploy_file(ROOT / "deploy/vllm/gpu-24g.yaml", machine / "gpu.yaml")),
        items=30,
        samples=1,
        start_timeout_s=60,
        root=machine / "results",
        catalog=catalog,
        config=machine / "no-config.yaml",
    )
    summary = await specialist.run_specialist(settings)
    m = summary["metrics"]
    assert summary["status"] == "measured"
    assert m["verified"] > 0
    shares = {s["model"]: s["acceptable"] for s in m["shares"]}
    assert shares["local/gemma-4-e4b+extract"] >= shares["local/gemma-4-e4b"]
    assert m["registered"]["done"] is True
    assert "local/gemma-4-e4b+extract" in catalog.read_text()
    assert (machine / "adapters" / "extract" / "adapter_config.json").exists()


async def test_the_serving_experiments_start_the_profile_s_own_command(machine: Path) -> None:
    profile = str(deploy_file(ROOT / "deploy/vllm/gpu-24g.yaml", machine / "gpu.yaml"))
    common: dict[str, Any] = {"profile": profile, "repeats": 1, "root": machine / "results"}
    e2 = await serving.run_e2(
        serving.ServingSettings(
            **common,
            workloads=("chat",),
            rates=(8.0,),
            duration_s=1.0,
            warmup_requests=1,
            warmup_s=0.1,
            usd_per_hour=1.2,
        )
    )
    assert e2["status"] == "measured"
    assert e2["metrics"]["model"] == "gpt-oss-20b"
    (chat,) = e2["metrics"]["workloads"]["chat"]
    assert chat["errors"] == 0
    assert chat["usd_per_million_output_tokens"] > 0
    assert not any("vllm bench serve" in note for note in e2["notes"])
    e4 = await serving.run_e4(
        serving.SpeculativeSettings(**common, concurrency=(2,), duration_s=0.5)
    )
    assert e4["status"] == "measured"
    assert set(e4["metrics"]["methods"]) == {"none", "ngram"}


async def test_e2_keeps_its_load_when_what_follows_it_fails(
    machine: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: sleep and wake are tried after hours of load, and a failed call lost all of it,
    # while a `vllm bench serve` that failed left no trace.
    async def refused(base_url: str) -> dict[str, float]:
        raise httpx.ConnectError("the server refused")

    monkeypatch.setattr(serving, "_sleep_wake", refused)
    profile = deploy_file(ROOT / "deploy/vllm/gpu-24g.yaml", machine / "gpu.yaml")
    raw = yaml.safe_load(profile.read_text())
    for server in raw["servers"].values():
        server["enable_sleep_mode"] = True
    profile.write_text(yaml.safe_dump(raw, sort_keys=False))
    summary = await serving.run_e2(
        serving.ServingSettings(
            profile=str(profile),
            workloads=("chat",),
            rates=(5.0,),
            duration_s=1.0,
            warmup_requests=1,
            warmup_s=0.1,
            repeats=1,
            root=machine / "results",
        )
    )
    assert summary["status"] == "measured"
    assert summary["metrics"]["workloads"]["chat"][0]["output_tokens_per_s"] > 0
    assert summary["metrics"]["sleep_wake"] is None
    notes = " ".join(summary["notes"])
    assert "Sleep and wake were not measured, because the server refused" in notes
    assert "`vllm bench serve` failed at 1 of its 1 points, first on chat at 5 a second" in notes
    assert "ValueError: no such rate" in notes
