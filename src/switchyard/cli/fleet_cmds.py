"""`switchyard fleet`, which plans, fetches, starts and stops local model servers (design section 10.3).

Each command takes a profile by name, such as `gpu-24g` or `cpu-dev`, or by
path. `plan` runs the VRAM planner on every vLLM server of a profile from
its config and weight index alone, `fetch` downloads the GGUF files that its
llama.cpp servers need, `up` checks and starts its servers, or prints their
commands with `--print`, `down` stops them, and `status` lists what runs. The
role 'specialist' is the base model of a profile's `specialist` block served
with the adapter that `switchyard bench specialist` trained, which only a
command that names the role starts, because it shares the GPU with the rest.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import typer
from rich.console import Console
from rich.table import Table

from switchyard.local import launcher, vram

fleet_app = typer.Typer(help="Plan, start and stop local model servers.", no_args_is_help=True)
console = Console()


SPECIALIST = "specialist"


def _roles(profile: launcher.Profile, role: str | None, path: Path | None = None) -> list[str]:
    """The roles a command acts on, where 'specialist' is the base of M17's specialist with
    its trained adapter, which only a command that names it starts (M29)."""
    if role is None:
        return list(profile.servers)
    if role == SPECIALIST and path is not None and launcher.specialist_block(path) is not None:
        return [role]
    if role not in profile.servers:
        raise typer.BadParameter(f"{profile.name} has no {role!r} server")
    return [role]


def _server(profile: launcher.Profile, name: str, path: Path) -> dict[str, Any]:
    """A role's server, or the specialist's base with its adapter when one has been trained."""
    if name != SPECIALIST or name in profile.servers:
        return profile.servers[name]
    block = launcher.specialist_block(path) or {}
    adapter = launcher.ADAPTERS_DIR / str(block.get("adapter"))
    return launcher.specialist_server(block, adapter if adapter.exists() else None)


def _kv_dtype(server: dict[str, Any]) -> str:
    dtype = str(server.get("kv_cache_dtype") or "auto")
    return "bf16" if dtype == "auto" else dtype


@fleet_app.command("plan")
def plan(
    profile: str = typer.Argument(..., help="Profile name or path"),
    role: str | None = typer.Option(None, help="Only this role's server"),
) -> None:
    """Size the KV cache of each vLLM server in a profile from its config and weight index."""
    path = launcher.find_profile(profile)
    prof = launcher.load_profile(path)
    for name in _roles(prof, role, path):
        server = _server(prof, name, path)
        if server.get("server", "vllm") != "vllm" or prof.gpu_gib is None:
            console.print(
                f"{name}: a {server.get('server')} server, which the GPU planner does not size"
            )
            continue
        config, weights = vram.fetch(str(server["model"]), server.get("revision"))
        shape = vram.shape_from_config(config)
        gpu = int(prof.gpu_gib * vram.GIB)
        result = vram.plan(
            gpu,
            weights,
            shape,
            max_model_len=int(server["max_model_len"]),
            kv_dtype=_kv_dtype(server),
            utilization=float(server.get("gpu_memory_utilization", 0.90)),
        )
        console.print(f"{name} ({server['model']}): {result.summary()}")
        wanted = int(server.get("max_num_seqs", 1))
        if result.sequences_at_full < wanted:
            console.print(
                f"  [yellow]max_num_seqs is {wanted}, but only {result.sequences_at_full} "
                f"sequences of full length fit[/yellow]"
            )
        best = vram.recommend(gpu, weights, shape)
        if best is not None:
            console.print(f"  recommended: {best.max_model_len:,} tokens in {best.kv_dtype}")


@fleet_app.command("fetch")
def fetch(
    profile: str = typer.Argument(..., help="Profile name or path"),
    role: str | None = typer.Option(None, help="Only this role's server"),
) -> None:
    """Download the GGUF files of a profile's llama.cpp servers, pinned to their commits."""
    prof = launcher.load_profile(launcher.find_profile(profile))
    for name in _roles(prof, role):
        server = prof.servers[name]
        if server.get("server") != "llamacpp":
            continue
        size = int(server.get("size_bytes") or 0) / vram.GIB
        console.print(f"{name}: {server['hf_repo']}/{server['gguf']}, {size:.1f} GiB")
        path = launcher.fetch_gguf(server)
        console.print(f"  saved as {path}")


@fleet_app.command("up")
def up(
    profile: str = typer.Argument(..., help="Profile name or path"),
    role: str | None = typer.Option(None, help="Only this role's server"),
    print_only: bool = typer.Option(False, "--print", help="Print the commands, start nothing"),
    timeout_s: float = typer.Option(600.0, help="Seconds to wait for /health"),
) -> None:
    """Check and start a profile's servers, putting each sleep-mode server to sleep before the next."""
    path = launcher.find_profile(profile)
    prof = launcher.load_profile(path)
    roles = _roles(prof, role, path)
    for i, name in enumerate(roles):
        server = _server(prof, name, path)
        command = launcher.render(server)
        if command.server == "vllm":
            checked = launcher.validate_vllm(command)
            console.print(f"# flags checked against {checked}")
        if print_only:
            console.print(f"# {prof.server_name(name)}")
            console.print(command.shell(), soft_wrap=True, highlight=False)
            continue
        if (
            command.server == "llamacpp"
            and not (launcher.MODELS_DIR / str(server["gguf"])).exists()
        ):
            raise typer.BadParameter(
                f"{server['gguf']} is missing, so run `switchyard fleet fetch {profile}`"
            )
        pid = launcher.up(prof.server_name(name), command, timeout_s=timeout_s)
        console.print(f"{prof.server_name(name)} is up at {command.base_url} as process {pid}")
        if server.get("enable_sleep_mode") and i < len(roles) - 1:
            httpx.post(
                f"{command.base_url}/sleep", params={"level": 1}, timeout=120
            ).raise_for_status()
            console.print("  put to sleep so that the next server has the GPU")


@fleet_app.command("down")
def down(
    target: str = typer.Argument(..., help="Profile name or path, or one server's name"),
    role: str | None = typer.Option(None, help="Only this role's server"),
) -> None:
    """Stop servers with SIGTERM, and SIGKILL after 30 seconds."""
    try:
        path = launcher.find_profile(target)
        prof = launcher.load_profile(path)
        names = [prof.server_name(r) for r in _roles(prof, role, path)]
    except FileNotFoundError:
        names = [target]
    for name in names:
        stopped = launcher.down(name)
        console.print(f"{name}: {'stopped' if stopped else 'was not running'}")


@fleet_app.command("status")
def status(fleet_file: Path = typer.Option(launcher.FLEET_FILE, help="Fleet record")) -> None:
    """List the servers that `fleet up` started and whether each still runs."""
    table = Table(show_header=True)
    for column in ("name", "server", "model", "url", "pid", "running"):
        table.add_column(column)
    for name, entry in sorted(launcher.fleet(fleet_file).items()):
        alive = launcher.is_running(int(entry["pid"]))
        table.add_row(
            name,
            str(entry.get("server")),
            str(entry.get("model")),
            str(entry.get("base_url")),
            str(entry["pid"]),
            "yes" if alive else "no",
        )
    console.print(table)
