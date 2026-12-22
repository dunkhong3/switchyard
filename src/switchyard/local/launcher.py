"""Rendering and launching local serving profiles (design section 10.3).

A profile is a YAML file in `deploy/vllm/` or `deploy/llamacpp/` for one
hardware profile of design section 10.2, which lists a server for each role
it fills. Each server names its kind, which is `vllm`, `llamacpp` or `fake`,
and its settings, and rendering turns it into a command line. Every vLLM flag is
checked against `vllm serve --help` of the installed version, because flags
are renamed between releases, and when vLLM is not installed here the check
uses the saved flag list of the pinned version instead. A flag written with
a dot, such as `--structured-outputs-config.backend`, sets one key of a JSON
argument, so it is known when the part before the dot is. Sleep mode, which
needs `VLLM_SERVER_DEV_MODE=1` and so exposes the sleep endpoints, is allowed
only on a server bound to loopback. Starting a server writes its log to
`var/logs/<server>-<name>.log`, waits for `/health` and records the process
in `var/fleet.json`, and stopping it sends SIGTERM and then, after 30
seconds, SIGKILL. A `fake` server is the fake vLLM server of design section
10.7, which is how the tests bring a fleet up and down. A llama.cpp model is
a GGUF file, which is llama.cpp's single-file format for weights, and
`fetch_gguf` downloads it pinned to its commit into `var/models/` after
checking that at least 20% of the disk stays free (design section 0.3).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import httpx
import yaml

LOOPBACK = {"127.0.0.1", "localhost", "::1"}
FLEET_FILE = Path("var/fleet.json")
LOGS_DIR = Path("var/logs")
PINNED_VLLM = "v0.34.0"
PINNED_FLAGS = Path(__file__).with_name("vllm_serve_flags_v0.34.0.txt")

# Profile fields and the vLLM flags they become, in the order they are rendered.
VLLM_FLAGS = {
    "revision": "--revision",
    "served_model_name": "--served-model-name",
    "host": "--host",
    "port": "--port",
    "gpu_memory_utilization": "--gpu-memory-utilization",
    "max_model_len": "--max-model-len",
    "max_num_seqs": "--max-num-seqs",
    "max_num_batched_tokens": "--max-num-batched-tokens",
    "kv_cache_dtype": "--kv-cache-dtype",
    "quantization": "--quantization",
    "enable_prefix_caching": "--enable-prefix-caching",
    "enable_auto_tool_choice": "--enable-auto-tool-choice",
    "tool_call_parser": "--tool-call-parser",
    "reasoning_parser": "--reasoning-parser",
    "structured_outputs_backend": "--structured-outputs-config.backend",
    "speculative_config": "--speculative-config",
    "enable_sleep_mode": "--enable-sleep-mode",
    "enable_lora": "--enable-lora",
    "max_lora_rank": "--max-lora-rank",
    "max_loras": "--max-loras",
    "lora_modules": "--lora-modules",
}
# Keys of a profile's `specialist` block that describe the specialist of M17 rather than its
# server, which the server never sees (M29).
SPECIALIST_KEYS = ("base", "family", "adapter")
ADAPTERS_DIR = Path("var/adapters")
LLAMACPP_FLAGS = {
    "host": "--host",
    "port": "--port",
    "context": "--ctx-size",
    "parallel": "--parallel",
    "gpu_layers": "--n-gpu-layers",
    "threads": "--threads",
    "alias": "--alias",
}


@dataclass(frozen=True)
class Command:
    server: str
    argv: list[str]
    port: int
    host: str
    env: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    model: str = ""
    health_path: str = "/health"

    def shell(self) -> str:
        prefix = " ".join(f"{k}={v}" for k, v in sorted(self.env.items()))
        return (prefix + " " if prefix else "") + " ".join(_quote(a) for a in self.argv)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


def _quote(arg: str) -> str:
    return arg if re.fullmatch(r"[\w@%+=:,./-]+", arg) else "'" + arg.replace("'", "'\\''") + "'"


MODELS_DIR = Path("var/models")
MIN_FREE_SHARE = 0.20


@dataclass(frozen=True)
class Profile:
    name: str
    hardware: str
    gpu_gib: float | None
    servers: dict[str, dict[str, Any]]

    def server_name(self, role: str) -> str:
        return f"{self.name}-{role}"


def load_profile(path: Path) -> Profile:
    raw: Any = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict) or not isinstance(cast(dict[str, Any], raw).get("servers"), dict):
        raise ValueError(f"{path} is not a profile with servers")
    data = cast(dict[str, Any], raw)
    gpu = data.get("gpu_gib")
    return Profile(
        name=path.stem,
        hardware=str(data.get("hardware", path.stem)),
        gpu_gib=float(gpu) if gpu is not None else None,
        servers=cast(dict[str, dict[str, Any]], data["servers"]),
    )


def find_profile(name: str, root: Path = Path("deploy")) -> Path:
    """A profile by file path or by name under `deploy/vllm/` or `deploy/llamacpp/`."""
    given = Path(name)
    if given.suffix in (".yaml", ".yml") and given.exists():
        return given
    for folder in ("vllm", "llamacpp"):
        candidate = root / folder / f"{name}.yaml"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"no profile named {name!r} in {root}/vllm or {root}/llamacpp")


def specialist_block(path: Path) -> dict[str, Any] | None:
    """A profile's `specialist` block, which names the base model of M17's specialist, its
    family of prompts, its adapter and how to serve the base, or None when it has none."""
    raw: Any = yaml.safe_load(path.read_text())
    block = cast(dict[str, Any], raw).get("specialist") if isinstance(raw, dict) else None
    return dict(cast(dict[str, Any], block)) if isinstance(block, dict) else None


def specialist_server(
    block: dict[str, Any], adapter_dir: Path | None, rank: int | None = None
) -> dict[str, Any]:
    """The server of a specialist block, serving its trained adapter beside the base when
    there is one, under the adapter's own name (M29)."""
    server = {k: v for k, v in block.items() if k not in (*SPECIALIST_KEYS, "max_lora_rank")}
    if adapter_dir is not None:
        server["enable_lora"] = True
        server["max_lora_rank"] = rank or int(block.get("max_lora_rank", 16))
        server["lora_modules"] = [f"{block['adapter']}={adapter_dir.resolve()}"]
    return server


def _address(profile: dict[str, Any], default_port: int) -> tuple[str, int]:
    return str(profile.get("host", "127.0.0.1")), int(profile.get("port", default_port))


def render_vllm(profile: dict[str, Any]) -> Command:
    host, port = _address(profile, 8001)
    values = {**profile, "host": host, "port": port}
    argv = ["vllm", "serve", str(profile["model"])]
    for name, flag in VLLM_FLAGS.items():
        value = values.get(name)
        if value is None or value is False:
            continue
        if value is True:
            argv.append(flag)
        elif isinstance(value, dict):
            argv += [flag, json.dumps(value, sort_keys=True, separators=(",", ":"))]
        elif isinstance(value, list):
            argv += [flag, *(str(v) for v in cast(list[Any], value))]
        else:
            argv += [flag, str(value)]
    argv += [str(a) for a in cast(list[Any], profile.get("extra_args", []))]
    env: dict[str, str] = {}
    if profile.get("enable_sleep_mode"):
        if host not in LOOPBACK:
            raise ValueError(
                "sleep mode needs VLLM_SERVER_DEV_MODE=1, which is allowed only on loopback"
            )
        env["VLLM_SERVER_DEV_MODE"] = "1"
    name = str(profile.get("served_model_name") or profile["model"])
    return Command("vllm", argv, port, host, env, name)


def known_flags(help_text: str) -> set[str]:
    return set(re.findall(r"--[a-z][\w.-]*", help_text))


def unknown_flags(argv: list[str], known: set[str]) -> list[str]:
    """Flags in a rendered command that the given flag list does not have."""
    out: list[str] = []
    for arg in argv:
        if not arg.startswith("--"):
            continue
        flag = arg.split("=")[0].rstrip("+")
        if flag not in known and flag.split(".")[0] not in known:
            out.append(flag)
    return out


def validate_vllm(command: Command, help_text: str | None = None) -> str:
    """Check every flag against the installed vLLM, or the pinned version's saved list without it.

    It raises on an unknown flag and otherwise says what it checked against.
    """
    source = "the installed vLLM's `vllm serve --help`"
    if help_text is None:
        if shutil.which("vllm") is not None:
            done = subprocess.run(
                ["vllm", "serve", "--help=all"],
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            help_text = done.stdout + done.stderr
        else:
            help_text = PINNED_FLAGS.read_text()
            source = f"the saved flags of vLLM {PINNED_VLLM}, because vLLM is not installed here"
    unknown = unknown_flags(command.argv, known_flags(help_text))
    if unknown:
        raise ValueError(f"vLLM does not know {', '.join(unknown)} (checked against {source})")
    return source


def render_llamacpp(profile: dict[str, Any], models_dir: Path = MODELS_DIR) -> Command:
    host, port = _address(profile, 8002)
    values = {**profile, "host": host, "port": port}
    argv = ["llama-server", "--model", str(models_dir / str(profile["gguf"]))]
    for name, flag in LLAMACPP_FLAGS.items():
        value = values.get(name)
        if value is not None:
            argv += [flag, str(value)]
    # Metrics feed the scraper, and Jinja templates are what llama.cpp needs for tool calls.
    argv += ["--metrics", "--jinja"]
    argv += [str(a) for a in cast(list[Any], profile.get("extra_args", []))]
    return Command("llamacpp", argv, port, host, {}, str(profile.get("alias") or profile["gguf"]))


def free_share_after(path: Path, extra_bytes: int) -> float:
    usage = shutil.disk_usage(path)
    return (usage.free - extra_bytes) / usage.total


def fetch_gguf(profile: dict[str, Any], models_dir: Path = MODELS_DIR) -> Path:
    """Download a llama.cpp server's GGUF file, pinned to its commit, unless it is already here."""
    target = models_dir / str(profile["gguf"])
    if target.exists():
        return target
    models_dir.mkdir(parents=True, exist_ok=True)
    size = int(profile.get("size_bytes") or 0)
    if free_share_after(models_dir, size) < MIN_FREE_SHARE:
        raise OSError(f"downloading {target.name} would leave less than 20% of the disk free")
    import huggingface_hub

    hub: Any = huggingface_hub
    hub.hf_hub_download(
        str(profile["hf_repo"]),
        str(profile["gguf"]),
        revision=str(profile["revision"]),
        local_dir=models_dir,
    )
    expected = profile.get("sha256")
    if expected and sha256_of(target) != expected:
        target.unlink()
        raise ValueError(f"{target.name} does not match its published SHA-256, so it was removed")
    return target


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def render_fake(profile: dict[str, Any]) -> Command:
    host, port = _address(profile, 8001)
    argv = [sys.executable, "-m", "switchyard.cli.main", "fake-backend"]
    argv += ["--profile", str(profile["profile_file"]), "--host", host, "--port", str(port)]
    if "time_scale" in profile:
        argv += ["--time-scale", str(profile["time_scale"])]
    return Command("fake", argv, port, host, {}, str(profile.get("name", "fake")))


def render(server: dict[str, Any]) -> Command:
    kind = server.get("server", "vllm")
    if kind == "llamacpp":
        return render_llamacpp(server)
    if kind == "fake":
        return render_fake(server)
    if kind == "vllm":
        return render_vllm(server)
    raise ValueError(f"unknown server kind {kind!r}")


def installed(command: Command) -> bool:
    return Path(command.argv[0]).exists() or shutil.which(command.argv[0]) is not None


def fleet(path: Path = FLEET_FILE) -> dict[str, Any]:
    if not path.exists():
        return {}
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def _save_fleet(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def is_running(pid: int) -> bool:
    """Whether a process still runs, reaping it first when it is our own exited child."""
    try:
        done, _ = os.waitpid(pid, os.WNOHANG)
        if done == pid:
            return False
    except ChildProcessError:
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_healthy(url: str, timeout_s: float, pid: int | None = None) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            if httpx.get(url, timeout=2.0).status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        if pid is not None and not is_running(pid):
            return False
        time.sleep(0.5)
    return False


def up(
    name: str,
    command: Command,
    *,
    timeout_s: float = 600.0,
    logs: Path = LOGS_DIR,
    fleet_file: Path = FLEET_FILE,
) -> int:
    """Start a server, wait for `/health` and record it, returning its process ID.

    A server that stops on its own first raises an error with the last line it logged.
    """
    if not installed(command):
        raise FileNotFoundError(f"{command.argv[0]} is not installed")
    running = fleet(fleet_file).get(name)
    if running is not None and is_running(int(running["pid"])):
        raise RuntimeError(f"{name} is already running")
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"{command.server}-{name}.log"
    with log_path.open("ab") as log:
        proc = subprocess.Popen(
            command.argv,
            env={**os.environ, **command.env},
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    if not wait_healthy(f"{command.base_url}{command.health_path}", timeout_s, proc.pid):
        if not is_running(proc.pid):
            said = log_path.read_text(errors="replace").strip().splitlines()[-1:] or ["nothing"]
            raise RuntimeError(f"{name} stopped before it was healthy, see {log_path}: {said[0]}")
        proc.kill()
        proc.wait()
        raise TimeoutError(
            f"{name} did not become healthy within {timeout_s:.0f} s, see {log_path}"
        )
    data = fleet(fleet_file)
    data[name] = {
        "pid": proc.pid,
        "server": command.server,
        "model": command.model,
        "base_url": command.base_url,
        "argv": command.argv,
        "log": str(log_path),
    }
    _save_fleet(data, fleet_file)
    return proc.pid


def down(name: str, *, grace_s: float = 30.0, fleet_file: Path = FLEET_FILE) -> bool:
    """Stop a recorded server with SIGTERM, then SIGKILL after the grace period."""
    data = fleet(fleet_file)
    entry = data.pop(name, None)
    if entry is None:
        return False
    pid = int(entry["pid"])
    if is_running(pid):
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + grace_s
        while is_running(pid) and time.monotonic() < deadline:
            time.sleep(0.2)
        if is_running(pid):
            os.kill(pid, signal.SIGKILL)
    _save_fleet(data, fleet_file)
    return True
