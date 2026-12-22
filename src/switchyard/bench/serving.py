"""Experiments E2 and E4, which measure how a local server serves (design section 15.3).

E2 starts a profile's server, sends each workload of design section 15.3 as
open-loop Poisson load at each request rate, and records TTFT, TPOT, ITL,
throughput and goodput, with the GPU's power drawn from `nvidia-smi` ten
times a second and turned into joules per output token, its memory in use,
the cost per million output tokens at each rate when the GPU's hourly price
is given, and, for a server with sleep mode, the time a sleep and a wake
take. When vLLM is installed, the same sweep also runs through
`vllm bench serve` for engine-level numbers. E4 restarts the server once
for each speculative-decoding method, which drafts several tokens cheaply
and lets the model check them in one step, and measures the TPOT speedup
over no drafts at each concurrency and the concurrency where the speedup
falls below one.

Both have a dry run, which runs the whole pipeline against the fake server
with short points, so the pipeline is known to work before H3 brings a GPU.
A dry run measures nothing about real serving, and its summary says so.
"""

from __future__ import annotations

import asyncio
import shutil
import statistics
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from switchyard.bench.gateway_bench import free_port
from switchyard.bench.loadgen import (
    WORKLOADS,
    OpenAISender,
    Sample,
    bodies,
    closed_loop,
    measured,
    open_loop,
    poisson_offsets,
    summarize,
)
from switchyard.bench.plots import e2_plots, e4_plot
from switchyard.bench.publish import write_report
from switchyard.bench.runs import Run, environment
from switchyard.bench.served import START_TIMEOUT_S
from switchyard.core.clients import Clients
from switchyard.local import launcher

FAKE_PROFILE = (
    Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "fake_profiles" / "default.yaml"
)
BENCH_FLAGS = Path(launcher.__file__).with_name("vllm_bench_serve_flags_v0.34.0.txt")
GOODPUT_SHARE = 0.95


class PowerSampler:
    """GPU power and memory from `nvidia-smi` ten times a second, in a thread, while a point runs."""

    def __init__(self, interval_s: float = 0.1) -> None:
        self.interval_s = interval_s
        self.samples: list[tuple[float, float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.available = shutil.which("nvidia-smi") is not None

    def _read(self) -> tuple[float, float] | None:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=power.draw,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
        )
        rows = [line.split(",") for line in done.stdout.strip().splitlines() if line.strip()]
        if done.returncode != 0 or not rows:
            return None
        return sum(float(r[0]) for r in rows), sum(float(r[1]) for r in rows)

    def _loop(self) -> None:
        while not self._stop.is_set():
            read = self._read()
            if read is not None:
                self.samples.append((time.perf_counter(), *read))
            self._stop.wait(self.interval_s)

    def __enter__(self) -> PowerSampler:
        if self.available:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def joules(self) -> float | None:
        """Energy over the samples by the trapezoid rule, in joules."""
        if len(self.samples) < 2:
            return None
        return sum(
            (b[0] - a[0]) * (a[1] + b[1]) / 2
            for a, b in zip(self.samples, self.samples[1:], strict=False)
        )

    def peak_memory_mib(self) -> float | None:
        return max((s[2] for s in self.samples), default=None)


def engine_bench_command(
    base_url: str, model: str, served: str, workload: str, rate: float, n: int, out: Path, seed: int
) -> list[str]:
    w = WORKLOADS[workload]
    argv = [
        "vllm", "bench", "serve", "--backend", "openai-chat", "--base-url", base_url,
        "--endpoint", "/v1/chat/completions", "--model", model, "--served-model-name", served,
        "--dataset-name", "random", "--random-input-len", str(w.input_tokens - w.shared_prefix_tokens),
        "--random-output-len", str(w.output_tokens), "--random-prefix-len", str(w.shared_prefix_tokens),
        "--request-rate", f"{rate:g}", "--num-prompts", str(n), "--seed", str(seed), "--ignore-eos",
        "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,90,99",
        "--goodput", "ttft:1000", "tpot:50", "--save-result", "--result-dir", str(out),
        "--result-filename", f"{workload}-{rate:g}.json",
    ]  # fmt: skip
    unknown = launcher.unknown_flags(argv, launcher.known_flags(BENCH_FLAGS.read_text()))
    if unknown:
        raise ValueError(
            f"vllm bench serve {launcher.PINNED_VLLM} does not know {', '.join(unknown)}"
        )
    return argv


@dataclass
class Server:
    """The server under test, started from a profile or, in a dry run, the fake server."""

    command: launcher.Command
    model: str
    hf_model: str
    sleep_mode: bool
    dry_run: bool
    folder: Path
    name: str = "server"

    @property
    def fleet_file(self) -> Path:
        return self.folder / "fleet.json"

    def start(self, timeout_s: float) -> None:
        launcher.up(
            self.name,
            self.command,
            timeout_s=timeout_s,
            logs=self.folder / "logs",
            fleet_file=self.fleet_file,
        )

    def stop(self) -> None:
        launcher.down(self.name, grace_s=30, fleet_file=self.fleet_file)


def server_for(
    profile: str,
    role: str | None,
    folder: Path,
    *,
    dry_run: bool,
    speculative: dict[str, Any] | None = None,
) -> Server:
    if dry_run:
        fake = {
            "profile_file": str(FAKE_PROFILE),
            "port": free_port(),
            "time_scale": 0.02,
            "name": "fake",
        }
        return Server(launcher.render_fake(fake), "fake/small", "fake/small", False, True, folder)
    prof = launcher.load_profile(launcher.find_profile(profile))
    name = role or next(iter(prof.servers))
    server = dict(prof.servers[name])
    if speculative is not None:
        server["speculative_config"] = speculative
    command = launcher.render(server)
    if command.server == "vllm":
        launcher.validate_vllm(command)
    hf = str(server.get("model") or server.get("hf_repo") or command.model)
    return Server(command, command.model, hf, bool(server.get("enable_sleep_mode")), False, folder)


@dataclass
class ServingSettings:
    profile: str = "gpu-24g"
    role: str | None = None
    workloads: tuple[str, ...] = ("chat", "extraction", "agent")
    rates: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)
    duration_s: float = 300.0
    repeats: int = 3
    warmup_requests: int = 50
    warmup_s: float = 60.0
    usd_per_hour: float | None = None
    dry_run: bool = False
    seed: int = 7
    start_timeout_s: float = START_TIMEOUT_S
    root: Path = Path("results")

    @classmethod
    def dry(cls, **kw: Any) -> ServingSettings:
        base: dict[str, Any] = {
            "rates": (2.0, 8.0),
            "duration_s": 3.0,
            "repeats": 1,
            "warmup_requests": 2,
            "warmup_s": 0.5,
            "dry_run": True,
        }
        return cls(**{**base, **kw})


def _row(summary: dict[str, Any]) -> dict[str, Any]:
    lat = summary["latency"]

    def p(name: str, q: str) -> float | None:
        stats = lat.get(name)
        return None if stats is None else stats[q]

    return {
        "requests": summary["requests"],
        "errors": summary["errors"],
        "ttft_p50_ms": p("ttft_ms", "p50"),
        "ttft_p99_ms": p("ttft_ms", "p99"),
        "tpot_p50_ms": p("tpot_ms", "p50"),
        "tpot_p99_ms": p("tpot_ms", "p99"),
        "itl_p50_ms": p("itl_ms", "p50"),
        "itl_p99_ms": p("itl_ms", "p99"),
        "e2e_p50_ms": p("e2e_ms", "p50"),
        "e2e_p99_ms": p("e2e_ms", "p99"),
        "output_tokens_per_s": summary["throughput"]["output_tokens_per_s"],
        "total_tokens_per_s": summary["throughput"]["total_tokens_per_s"],
        "goodput_share": summary["goodput"]["share"],
        "goodput_per_s": summary["goodput"]["requests_per_s"],
    }


def _median_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in rows[0]:
        values = [r[key] for r in rows if isinstance(r.get(key), int | float)]
        out[key] = statistics.median(values) if values else None
    return out


async def _sleep_wake(base_url: str, cycles: int = 3) -> dict[str, float]:
    sleeps: list[float] = []
    wakes: list[float] = []
    async with httpx.AsyncClient(timeout=600) as client:
        for _ in range(cycles):
            t = time.perf_counter()
            (await client.post(f"{base_url}/sleep", params={"level": 1})).raise_for_status()
            sleeps.append(time.perf_counter() - t)
            t = time.perf_counter()
            (await client.post(f"{base_url}/wake_up")).raise_for_status()
            wakes.append(time.perf_counter() - t)
    return {"sleep_s": statistics.median(sleeps), "wake_s": statistics.median(wakes)}


async def run_e2(settings: ServingSettings) -> dict[str, Any]:
    run = Run(
        "e2",
        root=settings.root,
        settings={k: str(v) for k, v in settings.__dict__.items()},
        seeds={"prompts": settings.seed},
    )
    server = server_for(settings.profile, settings.role, run.folder, dry_run=settings.dry_run)
    run.settings["command"] = server.command.shell()
    rows: list[dict[str, Any]] = []
    engine: list[str] = []
    sleep_wake: dict[str, float] | None = None
    server.start(settings.start_timeout_s)
    try:
        async with Clients(server.command.base_url, timeout=600) as clients:
            sender = OpenAISender(
                clients,
                f"{server.command.base_url}/v1",
                extra={} if server.dry_run else {"ignore_eos": True},
            )
            for repeat in range(settings.repeats):
                for workload in settings.workloads:
                    w = WORKLOADS[workload]
                    for rate in settings.rates:
                        # The warm-up comes on top, so a point is measured for its full duration.
                        n = max(4, int(rate * (settings.warmup_s + settings.duration_s)))
                        reqs = bodies(w, server.model, n, settings.seed + repeat)
                        with PowerSampler() as power:
                            samples: list[Sample] = await open_loop(
                                sender, reqs, poisson_offsets(rate, n, settings.seed + repeat)
                            )
                        kept = measured(samples, settings.warmup_requests, settings.warmup_s)
                        row = {
                            "repeat": repeat,
                            "workload": workload,
                            "rate": rate,
                            **_row(summarize(kept, w.kind, f"open loop, Poisson at {rate:g}/s")),
                        }
                        joules = power.joules()
                        output = sum(s.output_tokens for s in samples if s.ok)
                        row["joules_per_output_token"] = (
                            joules / output if joules is not None and output else None
                        )
                        row["gpu_memory_mib"] = power.peak_memory_mib()
                        if settings.usd_per_hour and row["output_tokens_per_s"]:
                            row["usd_per_million_output_tokens"] = (
                                settings.usd_per_hour / (row["output_tokens_per_s"] * 3600) * 1e6
                            )
                        rows.append(row)
                        # The load takes hours, so each point is saved as soon as it is measured
                        # and a run that ends early keeps the ones it has.
                        run.raw([row])
            if server.sleep_mode and not server.dry_run:
                try:
                    sleep_wake = await _sleep_wake(server.command.base_url)
                except httpx.HTTPError as exc:
                    why = str(exc) or type(exc).__name__
                    run.notes.append(f"Sleep and wake were not measured, because {why}")
        if not server.dry_run and shutil.which("vllm") is not None:
            out = run.folder / "vllm_bench"
            out.mkdir()
            failed: list[str] = []
            for workload in settings.workloads:
                for rate in settings.rates:
                    argv = engine_bench_command(
                        server.command.base_url,
                        server.hf_model,
                        server.model,
                        workload,
                        rate,
                        int(rate * settings.duration_s),
                        out,
                        settings.seed,
                    )
                    engine.append(" ".join(argv))
                    done = await asyncio.to_thread(
                        subprocess.run, argv, check=False, capture_output=True, text=True
                    )
                    if done.returncode != 0:
                        said = (done.stderr or done.stdout).strip().splitlines() or ["nothing"]
                        failed.append(f"{workload} at {rate:g} a second, which said: {said[-1]}")
            if failed:
                run.notes.append(
                    f"`vllm bench serve` failed at {len(failed)} of its {len(engine)} points, "
                    f"first on {failed[0]}"
                )
    finally:
        server.stop()
    workloads: dict[str, list[dict[str, Any]]] = {}
    for workload in settings.workloads:
        per_rate = []
        for rate in settings.rates:
            group = [r for r in rows if r["workload"] == workload and r["rate"] == rate]
            per_rate.append(
                {
                    "rate": rate,
                    **_median_rows(
                        [
                            {k: v for k, v in r.items() if k not in ("repeat", "workload", "rate")}
                            for r in group
                        ]
                    ),
                }
            )
        workloads[workload] = per_rate
    highest = {
        name: max(
            (r["rate"] for r in per_rate if (r["goodput_share"] or 0.0) >= GOODPUT_SHARE),
            default=None,
        )
        for name, per_rate in workloads.items()
    }
    metrics = {
        "server": server.command.server,
        "model": server.model,
        "workloads": workloads,
        "highest_rate_within_targets": highest,
        "sleep_wake": sleep_wake,
        "engine_bench": engine,
    }
    if not PowerSampler().available:
        run.notes.append("No NVIDIA GPU, so energy and GPU memory are not measured.")
    if settings.dry_run:
        run.notes.append(
            "A dry run against the fake server, which checks the pipeline and measures nothing about real serving."
        )
    e2_plots(metrics, run.folder)
    summary = run.finish(
        "dry_run" if settings.dry_run else "measured", metrics, environment_=environment()
    )
    write_report(run.folder, summary)
    return summary


@dataclass
class SpeculativeSettings:
    profile: str = "gpu-24g"
    role: str | None = None
    methods: tuple[str, ...] = ("none", "ngram")
    draft_model: str | None = None
    concurrency: tuple[int, ...] = (1, 4, 16, 64)
    duration_s: float = 120.0
    repeats: int = 3
    workload: str = "chat"
    dry_run: bool = False
    seed: int = 7
    start_timeout_s: float = START_TIMEOUT_S
    root: Path = Path("results")
    extra: dict[str, Any] = field(default_factory=lambda: dict[str, Any]())

    @classmethod
    def dry(cls, **kw: Any) -> SpeculativeSettings:
        base: dict[str, Any] = {
            "concurrency": (1, 4),
            "duration_s": 2.0,
            "repeats": 1,
            "dry_run": True,
        }
        return cls(**{**base, **kw})


def speculative_config(method: str, draft_model: str | None) -> dict[str, Any] | None:
    """vLLM's `speculative_config` for a method, where 'mtp' uses the model's own prediction heads."""
    if method == "none":
        return None
    if method == "ngram":
        return {"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4}
    if method == "mtp":
        return {"method": "mtp", "num_speculative_tokens": 1}
    if method == "eagle":
        if not draft_model:
            raise ValueError("an EAGLE draft needs --draft-model")
        return {"method": "eagle3", "model": draft_model, "num_speculative_tokens": 3}
    raise ValueError(f"unknown speculative method {method!r}")


async def _scrape_acceptance(client: httpx.AsyncClient, base_url: str) -> tuple[float, float]:
    text = (await client.get(f"{base_url}/metrics")).text
    accepted = drafted = 0.0
    for line in text.splitlines():
        if line.startswith("vllm:spec_decode_num_accepted_tokens_total"):
            accepted += float(line.rsplit(" ", 1)[1])
        elif line.startswith("vllm:spec_decode_num_draft_tokens_total"):
            drafted += float(line.rsplit(" ", 1)[1])
    return accepted, drafted


async def run_e4(settings: SpeculativeSettings) -> dict[str, Any]:
    run = Run(
        "e4",
        root=settings.root,
        settings={k: str(v) for k, v in settings.__dict__.items()},
        seeds={"prompts": settings.seed},
    )
    w = WORKLOADS[settings.workload]
    rows: list[dict[str, Any]] = []
    for method in settings.methods:
        config = None if settings.dry_run else speculative_config(method, settings.draft_model)
        server = server_for(
            settings.profile,
            settings.role,
            run.folder,
            dry_run=settings.dry_run,
            speculative=config,
        )
        server.name = f"server-{method}"
        server.start(settings.start_timeout_s)
        try:
            async with Clients(server.command.base_url, timeout=600) as clients:
                sender = OpenAISender(
                    clients,
                    f"{server.command.base_url}/v1",
                    extra={} if server.dry_run else {"ignore_eos": True},
                )
                for repeat in range(settings.repeats):
                    for concurrency in settings.concurrency:
                        reqs = bodies(w, server.model, 10_000, settings.seed + repeat)
                        before = await _scrape_acceptance(clients.next(), server.command.base_url)
                        samples = await closed_loop(
                            sender,
                            lambda i, reqs=reqs: reqs[i % len(reqs)],
                            concurrency=concurrency,
                            duration_s=settings.duration_s,
                        )
                        after = await _scrape_acceptance(clients.next(), server.command.base_url)
                        summary = summarize(
                            measured(samples, 2 * concurrency, settings.duration_s),
                            w.kind,
                            f"closed loop, concurrency {concurrency}",
                        )
                        tpot = summary["latency"]["tpot_ms"]
                        drafted = after[1] - before[1]
                        row = {
                            "method": method,
                            "repeat": repeat,
                            "concurrency": concurrency,
                            "tpot_p50_ms": None if tpot is None else tpot["p50"],
                            "acceptance_rate": (after[0] - before[0]) / drafted
                            if drafted > 0
                            else None,
                            "output_tokens_per_s": summary["throughput"]["output_tokens_per_s"],
                        }
                        rows.append(row)
                        run.raw([row])
        finally:
            server.stop()
    methods: dict[str, list[dict[str, Any]]] = {}
    for method in settings.methods:
        per: list[dict[str, Any]] = []
        for concurrency in settings.concurrency:
            mine = [r for r in rows if r["method"] == method and r["concurrency"] == concurrency]
            base = [r for r in rows if r["method"] == "none" and r["concurrency"] == concurrency]
            tpot = statistics.median(
                [r["tpot_p50_ms"] for r in mine if r["tpot_p50_ms"]] or [float("nan")]
            )
            ref = statistics.median(
                [r["tpot_p50_ms"] for r in base if r["tpot_p50_ms"]] or [float("nan")]
            )
            acceptance = [r["acceptance_rate"] for r in mine if r["acceptance_rate"] is not None]
            per.append(
                {
                    "concurrency": concurrency,
                    "tpot_p50_ms": tpot,
                    "speedup": ref / tpot if tpot else None,
                    "acceptance_rate": statistics.median(acceptance) if acceptance else None,
                }
            )
        methods[method] = per
    crossover = {
        m: next(
            (r["concurrency"] for r in per if r["speedup"] is not None and r["speedup"] < 1.0), None
        )
        for m, per in methods.items()
        if m != "none"
    }
    metrics = {
        "workload": settings.workload,
        "methods": methods,
        "crossover_concurrency": crossover,
    }
    if settings.dry_run:
        run.notes.append(
            "A dry run against the fake server, which drafts nothing, so every speedup is noise around one."
        )
    e4_plot(metrics, run.folder / "speedup.png")
    summary = run.finish(
        "dry_run" if settings.dry_run else "measured", metrics, environment_=environment()
    )
    write_report(run.folder, summary)
    return summary
