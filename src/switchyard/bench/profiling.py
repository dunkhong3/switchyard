"""Where a routed gateway spends its time under E1's load (M24, ADR 0034).

E1 records a flame graph with py-spy where it can, but py-spy must run as root on macOS,
and this project never uses sudo, so this profile runs the gateway under pyinstrument,
which samples the stack from inside the process it runs and needs no special rights. It is
not a dependency of the project, so the command runs through uv with it added, as in
`uv run --with pyinstrument switchyard bench profile --label before`. The profile starts
E1's zero-latency fake upstream and one routed gateway under the profiler, sends E1's
closed-loop load for the given seconds, and stops the gateway, which makes pyinstrument
save what it sampled. It then sums, under the event loop only, which leaves out the
imports before the gateway serves, each frame's own time, which is its time less its
children's, by the package the frame belongs to, and gives a call into C to the package of
the Python frame that made it, because a system call that httpcore makes is httpcore's
cost. The shares are of the time the profiler sampled, under a profiler that slows Python
code more than C code, so they rank the costs rather than time them.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import yaml

from switchyard.bench.gateway_bench import (
    ZERO_LATENCY,
    E1Settings,
    cpu_seconds,
    free_port,
    gateway_config,
    run_point,
)
from switchyard.bench.runs import git_state
from switchyard.core.clients import Clients
from switchyard.local import launcher

INTERVAL_S = 0.0005
"""How often pyinstrument samples the gateway's stack."""

TOP = 12
"""How many packages and functions the summary names, the rest summed as 'other'."""

OUT = Path("docs/results/e1-profile")


class Frame(Protocol):
    """The parts of a pyinstrument frame that the summary reads."""

    @property
    def function(self) -> str: ...

    @property
    def file_path(self) -> str | None: ...

    @property
    def time(self) -> float: ...

    @property
    def children(self) -> Sequence[Frame]: ...


def package(path: str | None) -> str | None:
    """The package a frame's file belongs to, or None for C and the profiler's own frames."""
    if not path or path.startswith("<"):
        return None
    if "site-packages/" in path:
        return path.split("site-packages/", 1)[1].split("/", 1)[0].removesuffix(".py")
    if "/switchyard/" in path:
        return "switchyard"
    if "/lib/python3" in path:
        module = path.split("/lib/python3", 1)[1].split("/", 2)[1]
        return "stdlib-" + module.removesuffix(".py")
    return None


def qualified(frame: Frame) -> str:
    """A frame's function with its class, which pyinstrument keeps apart."""
    owner = getattr(frame, "class_name", None)
    return f"{owner}.{frame.function}" if owner else frame.function


def is_loop(frame: Frame) -> bool:
    """Whether a frame runs the event loop, under which the gateway serves."""
    path = frame.file_path or ""
    return qualified(frame) == "Runner.run" and path.endswith("asyncio/runners.py")


def own_times(root: Frame) -> tuple[dict[str, float], dict[str, float]]:
    """Each package's own time and each function's under the event loop, a C call counted
    for its caller, or under the whole tree when no frame runs the event loop."""
    packages: defaultdict[str, float] = defaultdict(float)
    functions: defaultdict[str, float] = defaultdict(float)
    everything = not any(is_loop(frame) for frame in _frames(root))

    def walk(frame: Frame, owner: str, caller: str, inside: bool) -> None:
        inside = inside or is_loop(frame)
        found = package(frame.file_path)
        here = owner if found is None else found
        name = caller if found is None else f"{found} {qualified(frame)}"
        if inside:
            own = frame.time - sum(child.time for child in frame.children)
            packages[here] += own
            functions[name] += own
        for child in frame.children:
            walk(child, here, name, inside)

    walk(root, "other", "other", everything)
    return dict(packages), dict(functions)


def _frames(root: Frame) -> list[Frame]:
    out: list[Frame] = []
    stack = [root]
    while stack:
        frame = stack.pop()
        out.append(frame)
        stack.extend(frame.children)
    return out


def shares(times: dict[str, float], total: float, top: int = TOP) -> dict[str, float]:
    """The largest shares by name, with the rest summed as 'other'."""
    ranked = sorted(times.items(), key=lambda kv: kv[1], reverse=True)
    named = {name: t / total for name, t in ranked if name != "other"}
    kept = dict(list(named.items())[:top])
    kept["other"] = max(0.0, 1.0 - sum(kept.values()))
    return kept


@dataclass
class ProfileSettings:
    label: str
    seconds: float = 15.0
    concurrency: int = 64
    seed: int = 7
    out: Path = OUT


async def _load(port: int, settings: ProfileSettings) -> tuple[int, float]:
    e1 = E1Settings(duration_s=settings.seconds)
    async with Clients(f"http://127.0.0.1:{port}", timeout=120) as clients:
        samples = await run_point(
            clients,
            f"http://127.0.0.1:{port}",
            "switchyard/auto",
            settings.concurrency,
            e1,
            settings.seed,
        )
    return sum(1 for s in samples if s.ok), settings.seconds


def profile_gateway(settings: ProfileSettings, folder: Path) -> dict[str, Any]:
    """Profile one routed gateway under E1's load and summarize where its time went.

    The summary goes to `settings.out` as `<label>.json`, which refuses a tree with
    uncommitted changes when that is `docs/results/`, as publishing a run does, and the
    profile itself stays in `folder` as text for a person to read.
    """
    import pyinstrument  # pyright: ignore[reportMissingImports]
    from pyinstrument.renderers import ConsoleRenderer  # pyright: ignore[reportMissingImports]
    from pyinstrument.session import Session  # pyright: ignore[reportMissingImports]

    git = git_state()
    if git.get("dirty") and settings.out.resolve().is_relative_to(Path("docs/results").resolve()):
        raise RuntimeError(
            "the tree has uncommitted changes, so the profile would not be its commit's"
        )
    folder.mkdir(parents=True, exist_ok=True)
    fleet_file = folder / "fleet.json"
    fake = folder / "zero_latency.yaml"
    fake.write_text(yaml.safe_dump({"models": {"fake/small": ZERO_LATENCY}, "time_scale": 1.0}))
    upstream = launcher.render_fake(
        {"profile_file": str(fake), "port": free_port(), "name": "upstream"}
    )
    launcher.up("upstream", upstream, timeout_s=60, logs=folder / "logs", fleet_file=fleet_file)
    session_path = folder / "gateway.pyisession"
    try:
        port = free_port()
        config = gateway_config(folder, "gateway", upstream.base_url, port, ledger=True)
        argv = [
            sys.executable,
            "-m",
            "pyinstrument",
            "--interval",
            str(INTERVAL_S),
            "--renderer",
            "session",
            "--outfile",
            str(session_path),
            "-m",
            "switchyard.cli.main",
            "serve",
            "--config",
            str(config),
        ]
        command = launcher.Command("gateway", argv, port, "127.0.0.1", health_path="/readyz")
        pid = launcher.up(
            "gateway", command, timeout_s=120, logs=folder / "logs", fleet_file=fleet_file
        )
        cpu0 = cpu_seconds(pid)
        ok, seconds = asyncio.run(_load(port, settings))
        cpu = (cpu_seconds(pid) or 0.0) - (cpu0 or 0.0)
        os.kill(pid, signal.SIGINT)
        deadline = time.monotonic() + 120
        while launcher.is_running(pid) and time.monotonic() < deadline:
            time.sleep(0.2)
    finally:
        for name in list(launcher.fleet(fleet_file)):
            launcher.down(name, grace_s=10, fleet_file=fleet_file)
    session = Session.load(str(session_path))
    text = ConsoleRenderer(unicode=False, color=False).render(session)
    (folder / "profile.txt").write_text(text)
    packages, functions = own_times(cast(Frame, session.root_frame()))
    total = sum(packages.values())
    summary = {
        "label": settings.label,
        "commit": (git.get("sha") or "")[:7],
        "dirty": bool(git.get("dirty")),
        "profiler": f"pyinstrument {pyinstrument.__version__}",
        "interval_s": INTERVAL_S,
        "concurrency": settings.concurrency,
        "seconds": seconds,
        "requests": ok,
        "requests_per_s": ok / seconds,
        "cpu_ms_per_request": cpu * 1000.0 / max(1, ok),
        "serving_s": total,
        "packages": shares(packages, total),
        "functions": shares(functions, total),
    }
    settings.out.mkdir(parents=True, exist_ok=True)
    (settings.out / f"{settings.label}.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
