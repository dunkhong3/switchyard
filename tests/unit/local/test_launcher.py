"""Rendering, checking and running serving profiles (design section 10.3)."""

from __future__ import annotations

import collections
import shutil
from pathlib import Path
from typing import Any

import pytest

from switchyard.local import launcher

DEPLOY = Path(__file__).resolve().parents[3] / "deploy"


def design_example() -> dict[str, Any]:
    return {
        "server": "vllm",
        "model": "openai/gpt-oss-20b",
        "revision": "abc123",
        "served_model_name": "gpt-oss-20b",
        "port": 8001,
        "gpu_memory_utilization": 0.90,
        "max_model_len": 32768,
        "max_num_seqs": 64,
        "enable_prefix_caching": True,
        "enable_auto_tool_choice": True,
        "tool_call_parser": "openai",
        "enable_sleep_mode": True,
        "speculative_config": {"method": "ngram", "num_speculative_tokens": 4},
        "lora_modules": ["a=/loras/a", "b=/loras/b"],
        "quantization": None,
    }


def test_the_design_s_example_renders_flag_for_flag() -> None:
    command = launcher.render(design_example())
    assert command.argv == [
        "vllm", "serve", "openai/gpt-oss-20b", "--revision", "abc123",
        "--served-model-name", "gpt-oss-20b", "--host", "127.0.0.1", "--port", "8001",
        "--gpu-memory-utilization", "0.9", "--max-model-len", "32768", "--max-num-seqs", "64",
        "--enable-prefix-caching", "--enable-auto-tool-choice", "--tool-call-parser", "openai",
        "--speculative-config", '{"method":"ngram","num_speculative_tokens":4}',
        "--enable-sleep-mode", "--lora-modules", "a=/loras/a", "b=/loras/b",
    ]  # fmt: skip
    assert command.env == {"VLLM_SERVER_DEV_MODE": "1"}
    shell = command.shell()
    assert shell.startswith("VLLM_SERVER_DEV_MODE=1 vllm serve openai/gpt-oss-20b --revision")
    assert """'{"method":"ngram","num_speculative_tokens":4}'""" in shell
    assert command.base_url == "http://127.0.0.1:8001"


def test_sleep_mode_is_refused_off_loopback() -> None:
    with pytest.raises(ValueError, match="loopback"):
        launcher.render({**design_example(), "host": "0.0.0.0"})
    open_server = launcher.render(
        {**design_example(), "host": "0.0.0.0", "enable_sleep_mode": False}
    )
    assert open_server.env == {}


def test_unknown_flags_fail_and_dotted_json_keys_pass() -> None:
    help_text = "--port --host --structured-outputs-config --max-model-len"
    ok = launcher.Command(
        "vllm",
        ["vllm", "serve", "m", "--structured-outputs-config.backend", "auto", "--port=1"],
        1,
        "h",
    )
    assert launcher.validate_vllm(ok, help_text) == "the installed vLLM's `vllm serve --help`"
    renamed = launcher.Command(
        "vllm", ["vllm", "serve", "m", "--guided-decoding-backend", "x"], 1, "h"
    )
    with pytest.raises(ValueError, match="--guided-decoding-backend"):
        launcher.validate_vllm(renamed, help_text)


@pytest.mark.parametrize("name", sorted(p.stem for p in (DEPLOY / "vllm").glob("*.yaml")))
def test_every_vllm_profile_uses_only_flags_of_the_pinned_version(name: str) -> None:
    profile = launcher.load_profile(launcher.find_profile(name, DEPLOY))
    assert profile.gpu_gib is not None
    pinned = launcher.PINNED_FLAGS.read_text()
    for server in profile.servers.values():
        command = launcher.render(server)
        assert launcher.unknown_flags(command.argv, launcher.known_flags(pinned)) == []
        assert len(str(server["revision"])) == 40


def test_llamacpp_profiles_point_at_pinned_gguf_files() -> None:
    for name in ("cpu-dev", "apple-silicon"):
        profile = launcher.load_profile(launcher.find_profile(name, DEPLOY))
        for server in profile.servers.values():
            command = launcher.render(server)
            assert command.server == "llamacpp"
            assert command.argv[:3] == ["llama-server", "--model", f"var/models/{server['gguf']}"]
            assert {"--metrics", "--jinja"} <= set(command.argv)
            assert len(str(server["revision"])) == 40
    cpu = launcher.render(
        launcher.load_profile(launcher.find_profile("cpu-dev", DEPLOY)).servers["small"]
    )
    assert cpu.argv[cpu.argv.index("--n-gpu-layers") + 1] == "0"


def test_profiles_are_found_by_name_or_path(tmp_path: Path) -> None:
    assert launcher.find_profile("gpu-24g", DEPLOY) == DEPLOY / "vllm" / "gpu-24g.yaml"
    assert launcher.find_profile(str(DEPLOY / "llamacpp" / "cpu-dev.yaml")).name == "cpu-dev.yaml"
    with pytest.raises(FileNotFoundError):
        launcher.find_profile("gpu-1000g", DEPLOY)
    bad = tmp_path / "bad.yaml"
    bad.write_text("model: x\n")
    with pytest.raises(ValueError, match="servers"):
        launcher.load_profile(bad)
    with pytest.raises(ValueError, match="unknown server"):
        launcher.render({"server": "tgi"})


def test_a_download_that_would_fill_the_disk_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = {"hf_repo": "org/model", "revision": "r", "gguf": "m.gguf", "size_bytes": 50}
    monkeypatch.setattr(launcher, "free_share_after", lambda path, extra: 0.19)
    with pytest.raises(OSError, match="20%"):
        launcher.fetch_gguf(server, tmp_path)
    (tmp_path / "m.gguf").write_bytes(b"x")
    assert launcher.fetch_gguf(server, tmp_path) == tmp_path / "m.gguf"
    digest = "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"  # pragma: allowlist secret
    assert launcher.sha256_of(tmp_path / "m.gguf") == digest


Usage = collections.namedtuple("Usage", "total used free")


def disk(monkeypatch: pytest.MonkeyPatch, free_share: float) -> None:
    """Make the disk look 100 GiB in size with `free_share` of it free, whatever the host has."""
    total = 100 * 2**30
    free = int(total * free_share)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: Usage(total, total - free, free))


def test_a_download_with_the_wrong_hash_is_removed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Regression: on a host with less than a fifth of its disk free, the free-space guard
    # refused before the hash was checked, so the disk is faked here.
    disk(monkeypatch, free_share=0.9)
    import huggingface_hub

    def download(repo: str, filename: str, *, revision: str, local_dir: Path) -> str:
        (Path(local_dir) / filename).write_bytes(b"tampered")
        return str(Path(local_dir) / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    server = {"hf_repo": "org/model", "revision": "r", "gguf": "m.gguf", "sha256": "0" * 64}
    with pytest.raises(ValueError, match="SHA-256"):
        launcher.fetch_gguf(server, tmp_path)
    assert not (tmp_path / "m.gguf").exists()


def test_a_download_that_would_fill_the_disk_is_refused_before_it_starts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import huggingface_hub

    calls: list[str] = []
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda *a, **k: calls.append("download")
    )
    # 10 GiB of a 100 GiB disk with 25 GiB free would leave 15%, under the 20% the guard keeps.
    disk(monkeypatch, free_share=0.25)
    server = {"hf_repo": "org/model", "revision": "r", "gguf": "m.gguf", "size_bytes": 10 * 2**30}
    with pytest.raises(OSError, match="less than 20% of the disk free"):
        launcher.fetch_gguf(server, tmp_path)
    assert calls == []
    assert launcher.free_share_after(tmp_path, 10 * 2**30) == pytest.approx(0.15)
