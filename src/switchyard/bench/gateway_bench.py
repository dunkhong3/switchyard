"""Experiment E1, which measures the latency the gateway adds (design sections 12.9 and 15.3).

A fake upstream that answers at once, which is the fake server with every
latency set to zero, is called directly and through the gateway at each
concurrency, and the gateway's added latency is the difference between the
two at the same concurrency in the same repetition. The gateway runs as its
own process, as it does in use, with the ledger on, in a second process with
it off and in a third with tracing on, and requests are either pinned to a
model or routed through the router. Each point is a closed loop, which keeps
a fixed number of requests in flight, because E1 asks what the gateway adds
at a given concurrency rather than how it behaves under an arrival rate. The
configs take turns within each repetition, so drift in the machine falls on
all of them alike. Each point waits until its gateway is idle, so it pays
for no work the point before it left, and each point sends prompts of its
own, because the gateway keys a session on the opening of a conversation,
and when every point sent the same prompts, 'routed' found the sessions
that 'pinned' had opened in the process they share.

The traced gateway traces every request and sends its spans over OTLP, which
is OpenTelemetry's wire format, to the fake upstream, which counts and drops
them, so the gap between 'routed_traced' and 'routed' is what tracing costs
the gateway itself. The gateways stop before the upstream, which makes the
traced one send the spans it still holds, so the run can say how many
arrived. Besides latency, a point records the gateway's CPU time per request
and its own stage timings from `switchyard_overhead_seconds`. The cost of
embedding a routing text is measured on its own with the configured
embedder, because the router embeds only when a learned predictor needs it,
which a fresh install does not have. A flame graph needs py-spy, which on
macOS must run as root, so a run there records why it has none.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from switchyard.bench.loadgen import (
    OpenAISender,
    Recorder,
    Sample,
    closed_loop,
    measured,
    summarize,
    text_of,
)
from switchyard.bench.plots import e1_plot
from switchyard.bench.publish import write_report
from switchyard.bench.runs import Run, environment
from switchyard.core.clients import Clients
from switchyard.local import launcher
from switchyard.providers.fake.server import TRACE_BYTES, TRACE_EXPORTS

CONFIGS = ("direct", "pinned", "routed", "routed_no_ledger", "routed_traced")
# The gateway process behind each config and the model it asks for, where 'switchyard/auto'
# lets the router choose.
TARGETS = {
    "pinned": ("gateway", "fake/small"),
    "routed": ("gateway", "switchyard/auto"),
    "routed_no_ledger": ("gateway_no_ledger", "switchyard/auto"),
    "routed_traced": ("gateway_traced", "switchyard/auto"),
}
# Every request is traced, which is the default, so a traced point shows the most tracing costs.
TRACE_SAMPLE_RATIO = 1.0
TRACE_RE = re.compile(rf"^({TRACE_EXPORTS}|{TRACE_BYTES}) ([0-9.eE+-]+)$")


@dataclass(frozen=True)
class GatewaySetup:
    """How one E1 gateway differs from the plain one, which keeps the ledger and does not trace."""

    ledger: bool = True
    tracing: bool = False


GATEWAYS = {
    "gateway": GatewaySetup(),
    "gateway_no_ledger": GatewaySetup(ledger=False),
    "gateway_traced": GatewaySetup(tracing=True),
}
ZERO_LATENCY = {
    "latency": {"ttft_ms_base": 0, "prefill_tps": 1.0e12, "tpot_ms": 0, "jitter_sigma": 0},
    "verbosity": {"mean_tokens": 16, "sd_tokens": 0},
    "capacity": {"max_num_seqs": 1_000_000, "decode_slowdown_per_seq": 0},
}
STAGE_RE = re.compile(r'^switchyard_overhead_seconds_(sum|count)\{stage="(\w+)"\} ([0-9.eE+-]+)$')


@dataclass
class E1Settings:
    concurrency: tuple[int, ...] = (1, 16, 64, 256)
    duration_s: float = 15.0
    repeats: int = 3
    configs: tuple[str, ...] = CONFIGS
    seed: int = 7
    embedding_texts: int = 200
    embedder: str = "BAAI/bge-small-en-v1.5"
    flamegraph: bool = True
    root: Path = Path("results")


def cpu_seconds(pid: int) -> float | None:
    """A process's user and system CPU time so far, from /proc on Linux and from ps elsewhere."""
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        fields = stat.read_text().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    out = subprocess.run(
        ["ps", "-o", "time=", "-p", str(pid)], capture_output=True, text=True, check=False
    )
    text = out.stdout.strip()
    if not text:
        return None
    seconds = 0.0
    for part in text.replace("-", ":").split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def settle(
    pid: int, *, busy_ms: float = 50.0, interval_s: float = 0.5, timeout_s: float = 15.0
) -> bool:
    """Wait until a gateway uses less than `busy_ms` of CPU in an interval, which is a tenth of
    a core by default, so a point does not pay for work the point before it left behind, such as
    ledger rows still being written, and say whether it settled before the timeout."""
    deadline = time.monotonic() + timeout_s
    last = cpu_seconds(pid)
    while time.monotonic() < deadline:
        time.sleep(interval_s)
        now = cpu_seconds(pid)
        if now is None or last is None or (now - last) * 1000.0 < busy_ms:
            return True
        last = now
    return False


def stage_totals(metrics_text: str) -> dict[str, tuple[float, float]]:
    """The sum and count of each stage of `switchyard_overhead_seconds` in Prometheus text."""
    out: dict[str, list[float]] = {}
    for line in metrics_text.splitlines():
        m = STAGE_RE.match(line.strip())
        if m:
            kind, stage, value = m.groups()
            slot = out.setdefault(stage, [0.0, 0.0])
            slot[0 if kind == "sum" else 1] = float(value)
    return {k: (v[0], v[1]) for k, v in out.items()}


def trace_totals(metrics_text: str) -> dict[str, int]:
    """The OTLP exports and bytes the fake upstream has taken, from its Prometheus text."""
    out = {"exports": 0, "bytes": 0}
    for line in metrics_text.splitlines():
        m = TRACE_RE.match(line.strip())
        if m:
            out["exports" if m.group(1) == TRACE_EXPORTS else "bytes"] = int(float(m.group(2)))
    return out


def gateway_config(
    folder: Path, name: str, upstream: str, port: int, *, ledger: bool, tracing: bool = False
) -> Path:
    telemetry: dict[str, Any] = {"logging": {"level": "warning", "file": None}}
    if tracing:
        telemetry["tracing"] = {
            "enabled": True,
            "otlp_endpoint": f"{upstream}/v1/traces",
            "sample_ratio": TRACE_SAMPLE_RATIO,
        }
    raw = {
        "version": 1,
        "seed": 1234,
        "server": {"host": "127.0.0.1", "port": port},
        "auth": {"mode": "none"},
        "storage": {"db_url": f"sqlite+aiosqlite:///{folder / name}.db", "ledger": ledger},
        "telemetry": telemetry,
        "catalog": "catalog/models.yaml",
        "providers": [
            {
                "id": "upstream",
                "kind": "openai_compat",
                "profile": "vllm",
                "base_url": f"{upstream}/v1",
                "local": True,
            }
        ],
        "models": [{"id": "fake/small", "provider": "upstream"}],
        "apps": {
            "default": {
                "cache": {"exact": False, "semantic": False},
                "loop_guard": False,
                "limits": {"rpm": None, "tpm": None, "concurrent": None},
                "quality_floor": 0.0,
                "latency_slo_ms": 60_000,
            }
        },
        "reliability": {"admission": {"global_max_inflight": 100_000, "shed_loop_lag_ms": 60_000}},
        "router": {"embedder": {"model": "hash"}, "artifacts_dir": str(folder / "artifacts")},
        # E1 measures the request path, and its judge model is not one of its fakes, so an
        # audit could only fail with a warning while the gateway is being measured.
        "evals": {"judge_audit_rate": 0.0},
    }
    path = folder / f"{name}.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class Fleet:
    """The fake upstream and the gateways an E1 run's configs need, each its own process."""

    folder: Path
    configs: tuple[str, ...] = CONFIGS
    upstream: launcher.Command | None = None
    gateways: dict[str, launcher.Command] = field(
        default_factory=lambda: dict[str, launcher.Command]()
    )
    pids: dict[str, int] = field(default_factory=lambda: dict[str, int]())

    @property
    def fleet_file(self) -> Path:
        return self.folder / "fleet.json"

    def needed(self) -> list[str]:
        """The gateways the configs use, in the order of `GATEWAYS`."""
        names = {TARGETS[c][0] for c in self.configs if c in TARGETS}
        return [name for name in GATEWAYS if name in names]

    def start(self) -> None:
        profile = self.folder / "zero_latency.yaml"
        profile.write_text(
            yaml.safe_dump({"models": {"fake/small": ZERO_LATENCY}, "time_scale": 1.0})
        )
        self.upstream = launcher.render_fake(
            {"profile_file": str(profile), "port": free_port(), "name": "upstream"}
        )
        self.pids["upstream"] = launcher.up(
            "upstream",
            self.upstream,
            timeout_s=60,
            logs=self.folder / "logs",
            fleet_file=self.fleet_file,
        )
        for name in self.needed():
            port = free_port()
            setup = GATEWAYS[name]
            config = gateway_config(
                self.folder,
                name,
                self.upstream.base_url,
                port,
                ledger=setup.ledger,
                tracing=setup.tracing,
            )
            argv = [sys.executable, "-m", "switchyard.cli.main", "serve", "--config", str(config)]
            command = launcher.Command("gateway", argv, port, "127.0.0.1", health_path="/readyz")
            self.pids[name] = launcher.up(
                name, command, timeout_s=120, logs=self.folder / "logs", fleet_file=self.fleet_file
            )
            self.gateways[name] = command

    def stop_gateways(self) -> None:
        """Stop every gateway, which makes the traced one send the spans it still holds."""
        for name in self.gateways:
            launcher.down(name, grace_s=10, fleet_file=self.fleet_file)

    def stop(self) -> None:
        for name in list(launcher.fleet(self.fleet_file)):
            launcher.down(name, grace_s=10, fleet_file=self.fleet_file)

    def target(self, config: str) -> tuple[str, str, int | None]:
        """The base URL, the model to ask for and the gateway's process ID of a config."""
        assert self.upstream is not None
        if config == "direct":
            return self.upstream.base_url, "fake/small", None
        name, model = TARGETS[config]
        return self.gateways[name].base_url, model, self.pids[name]


@contextlib.contextmanager
def running(fleet: Fleet) -> Iterator[Fleet]:
    try:
        fleet.start()
        yield fleet
    finally:
        fleet.stop()


def point_seed(seed: int, repeat: int, concurrency: int, config: str) -> int:
    """The prompts' seed for one point, which differs for every point, because the gateway keys a
    session on the opening of its conversation, so two points that sent the same prompts to one
    process shared sessions, which made 'routed' carry the sessions 'pinned' had opened."""
    return seed * 1_000_003 + repeat * 10_007 + concurrency * 101 + CONFIGS.index(config)


def request_factory(model: str, seed: int) -> Any:
    def make(i: int) -> dict[str, Any]:
        text = text_of(48, random.Random(seed * 7_919 + i))
        return {
            "model": model,
            "messages": [{"role": "user", "content": f"{i} {text}"}],
            "max_tokens": 16,
        }

    return make


async def run_point(
    clients: Clients,
    base_url: str,
    model: str,
    concurrency: int,
    settings: E1Settings,
    seed: int,
) -> list[Sample]:
    sender = OpenAISender(clients, f"{base_url}/v1", stream=False)
    return await closed_loop(
        sender,
        request_factory(model, seed),
        concurrency=concurrency,
        duration_s=settings.duration_s,
    )


def spread(values: list[float]) -> dict[str, float]:
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def embedding_cost(model: str, n: int, seed: int) -> dict[str, Any]:
    """Time to embed one routing text that is not cached, with the embedder the router would use."""
    from switchyard.routing.embed import make_embedder

    embedder = make_embedder(model)
    try:
        embedder.embed(["warm up"])
    except Exception as exc:  # no network or no model files means the cost is not measured here
        return {"model": model, "measured": False, "reason": f"{type(exc).__name__}: {exc}"[:200]}
    recorder = Recorder()
    rng = random.Random(seed)
    for i in range(n):
        text = f"{i} {text_of(120, rng)}"
        t = time.perf_counter()
        embedder.embed([text])
        recorder.record((time.perf_counter() - t) * 1000.0)
    return {"model": model, "measured": True, "texts": n, "ms": recorder.stats()}


def flamegraph(pid: int, out: Path, seconds: int = 10) -> str | None:
    """Record a py-spy flame graph of the gateway, or say why there is none."""
    if shutil.which("py-spy") is None:
        return "py-spy is not installed"
    if sys.platform == "darwin":
        return "py-spy must run as root on macOS, and this project never uses sudo"
    done = subprocess.run(
        [
            "py-spy",
            "record",
            "--pid",
            str(pid),
            "--duration",
            str(seconds),
            "--format",
            "flamegraph",
            "--output",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return None if done.returncode == 0 else f"py-spy failed: {done.stderr.strip()[:200]}"


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Medians and ranges over repetitions, with each gateway config's latency over direct calls."""
    by_point: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in rows:
        by_point.setdefault((row["config"], row["concurrency"]), []).append(row)
    direct = {(r["repeat"], r["concurrency"]): r for r in rows if r["config"] == "direct"}
    points: list[dict[str, Any]] = []
    for (config, concurrency), group in sorted(
        by_point.items(), key=lambda kv: (CONFIGS.index(kv[0][0]), kv[0][1])
    ):
        point: dict[str, Any] = {
            "config": config,
            "concurrency": concurrency,
            "repeats": len(group),
        }
        for key in ("p50_ms", "p99_ms", "requests_per_s", "cpu_ms_per_request"):
            values = [r[key] for r in group if r.get(key) is not None]
            point[key] = spread(values) if values else None
        if config != "direct":
            for key in ("p50_ms", "p99_ms"):
                added = [
                    r[key] - direct[(r["repeat"], concurrency)][key]
                    for r in group
                    if (r["repeat"], concurrency) in direct
                ]
                point[f"added_{key}"] = spread(added) if added else None
            stages: dict[str, list[float]] = {}
            for r in group:
                for stage, ms in (r.get("stages_ms") or {}).items():
                    stages.setdefault(stage, []).append(ms)
            point["stages_ms"] = {k: statistics.median(v) for k, v in sorted(stages.items())}
        points.append(point)
    peak = {
        c: max(
            (
                p["requests_per_s"]["median"]
                for p in points
                if p["config"] == c and p["requests_per_s"]
            ),
            default=0.0,
        )
        for c in CONFIGS
    }
    return {"points": points, "peak_requests_per_s": peak}


async def run_e1(settings: E1Settings) -> dict[str, Any]:
    run = Run(
        "e1",
        root=settings.root,
        settings={k: str(v) for k, v in settings.__dict__.items()},
        seeds={"prompts": settings.seed},
    )
    run.notes.append(
        f"Closed loop at each concurrency for {settings.duration_s:g} s per point after dropping the first "
        f"50 requests, {settings.repeats} repetitions, configs interleaved within each repetition."
    )
    rows: list[dict[str, Any]] = []
    unsettled = 0
    tracing: dict[str, Any] | None = None
    flame_note: str | None = (
        "the routed point at concurrency 64 did not run" if settings.flamegraph else None
    )
    with running(Fleet(run.folder, settings.configs)) as fleet:
        async with Clients(fleet.target("direct")[0], timeout=120) as clients:
            for repeat in range(settings.repeats):
                for concurrency in settings.concurrency:
                    for config in settings.configs:
                        base, model, pid = fleet.target(config)
                        if pid and not await asyncio.to_thread(settle, pid):
                            unsettled += 1
                        cpu0 = cpu_seconds(pid) if pid else None
                        before = (
                            stage_totals((await clients.next().get(f"{base}/metrics")).text)
                            if pid
                            else {}
                        )
                        flame = None
                        if (
                            settings.flamegraph
                            and pid
                            and repeat == 0
                            and concurrency == 64
                            and config == "routed"
                        ):
                            flame = asyncio.create_task(
                                asyncio.to_thread(flamegraph, pid, run.folder / "flame.svg")
                            )
                        samples = await run_point(
                            clients,
                            base,
                            model,
                            concurrency,
                            settings,
                            point_seed(settings.seed, repeat, concurrency, config),
                        )
                        if flame is not None:
                            flame_note = await flame
                        kept = measured(samples, warmup_requests=50, warmup_s=settings.duration_s)
                        summary = summarize(
                            kept, "interactive", f"closed loop, concurrency {concurrency}"
                        )
                        e2e = summary["latency"]["e2e_ms"] or {}
                        row: dict[str, Any] = {
                            "repeat": repeat,
                            "concurrency": concurrency,
                            "config": config,
                            "requests": summary["requests"],
                            "errors": summary["errors"],
                            "p50_ms": e2e.get("p50"),
                            "p99_ms": e2e.get("p99"),
                            "requests_per_s": summary["throughput"]["requests_per_s"],
                        }
                        if pid:
                            cpu1 = cpu_seconds(pid)
                            if cpu0 is not None and cpu1 is not None and samples:
                                row["cpu_ms_per_request"] = (cpu1 - cpu0) * 1000.0 / len(samples)
                            after = stage_totals((await clients.next().get(f"{base}/metrics")).text)
                            row["stages_ms"] = {
                                stage: (s1 - before.get(stage, (0.0, 0.0))[0])
                                * 1000.0
                                / (n1 - before.get(stage, (0.0, 0.0))[1])
                                for stage, (s1, n1) in after.items()
                                if n1 > before.get(stage, (0.0, 0.0))[1]
                            }
                        failures = Counter(str(x.error) for x in samples if not x.ok)
                        if failures:
                            row["failures"] = dict(failures)
                        rows.append(row)
            if "gateway_traced" in fleet.gateways and fleet.upstream is not None:
                await asyncio.to_thread(fleet.stop_gateways)
                upstream_metrics = await clients.next().get(f"{fleet.upstream.base_url}/metrics")
                tracing = {
                    "sample_ratio": TRACE_SAMPLE_RATIO,
                    **trace_totals(upstream_metrics.text),
                }
    run.raw(rows)
    if unsettled:
        run.notes.append(
            f"{unsettled} points started while their gateway was still busy after 15 s of waiting, "
            "so they may include work left by the point before."
        )
    metrics = aggregate(rows)
    metrics["tracing"] = tracing
    if tracing is None:
        run.notes.append("Every gateway in this run had tracing off.")
    elif tracing["exports"]:
        run.notes.append(
            "The routed_traced config is routed with every request traced, and its gateway sent "
            f"the spans over OTLP to the fake upstream, which took {tracing['exports']} exports "
            f"of {tracing['bytes'] / 1e6:.1f} MB in all and dropped them, so the config measures "
            "the gateway's side of tracing and not a collector's."
        )
    else:
        run.notes.append(
            "The traced gateway sent no spans, so routed_traced measured making spans but not "
            "sending them."
        )
    metrics["embedding"] = (
        embedding_cost(settings.embedder, settings.embedding_texts, settings.seed)
        if settings.embedding_texts > 0
        else None
    )
    metrics["flamegraph"] = "flame.svg" if (run.folder / "flame.svg").exists() else None
    if flame_note is not None:
        run.notes.append(f"No flame graph, because {flame_note}.")
    failures: Counter[str] = Counter()
    for r in rows:
        failures.update(r.get("failures", {}))
    if failures:
        kinds = ", ".join(f"{n} {kind}" for kind, n in failures.most_common())
        run.notes.append(f"Requests that failed, by kind, which the latencies leave out: {kinds}.")
    run.notes.append(
        f"The load generator, the fake upstream and both gateways share this machine's "
        f"{os.cpu_count()} cores, so points at high concurrency include their competition for them."
    )
    e1_plot(metrics, run.folder / "overhead.png")
    summary = run.finish("measured", metrics, environment_=environment())
    write_report(run.folder, summary)
    return summary
