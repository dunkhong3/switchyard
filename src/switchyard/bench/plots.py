"""The standard benchmark plots (design section 15.4).

One module draws every plot, so a model, a policy or a config keeps the same
color everywhere. The colors are the Okabe-Ito palette, which stays
distinguishable for the common kinds of color blindness, every axis names
its unit, and every point that has a spread is drawn with it, which for a
benchmark is the range over repetitions.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000")
FIXED = {
    "direct": "#000000",
    "pinned": "#0072B2",
    "routed": "#E69F00",
    "routed_no_ledger": "#009E73",
    "routed_traced": "#D55E00",
    "none": "#000000",
    "ngram": "#0072B2",
    "eagle": "#D55E00",
    "local": "#0072B2",
    "hosted": "#D55E00",
    "local_first": "#000000",
    "utility": "#E69F00",
    "utility_congestion": "#009E73",
    "hedging": "#CC79A7",
}


# The marks that names of one color take in turn within a plot.
MARKS = ("o", "s", "^", "D", "v", "P", "X", "*")


def color_for(name: str) -> str:
    """A fixed color for a known name and a stable one from the palette for any other."""
    if name in FIXED:
        return FIXED[name]
    return PALETTE[int(hashlib.sha256(name.encode()).hexdigest(), 16) % len(PALETTE)]


def looks_for(names: Sequence[str]) -> list[tuple[str, str]]:
    """A color and a mark for each name of one plot. The palette is short, so names that keep
    their own color everywhere can meet in one, and then each takes a mark of its own."""
    met: Counter[str] = Counter()
    looks: list[tuple[str, str]] = []
    for color in map(color_for, names):
        looks.append((color, MARKS[met[color] % len(MARKS)]))
        met[color] += 1
    return looks


def _errorbar(
    ax: Any, xs: Sequence[float], cells: Sequence[dict[str, float] | None], label: str
) -> None:
    pts = [(x, c) for x, c in zip(xs, cells, strict=True) if c is not None]
    if not pts:
        return
    x = [p[0] for p in pts]
    mid = [p[1]["median"] for p in pts]
    low = [p[1]["median"] - p[1]["min"] for p in pts]
    high = [p[1]["max"] - p[1]["median"] for p in pts]
    ax.errorbar(
        x, mid, yerr=[low, high], label=label, color=color_for(label), marker="o", capsize=3
    )


def e1_plot(metrics: dict[str, Any], path: Path) -> Path:
    """Added p50 and p99 latency against concurrency, for each gateway config."""
    points = metrics["points"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, key, title in (
        (axes[0], "added_p50_ms", "Added p50"),
        (axes[1], "added_p99_ms", "Added p99"),
    ):
        for config in sorted({p["config"] for p in points if p["config"] != "direct"}):
            mine = sorted(
                (p for p in points if p["config"] == config), key=lambda p: p["concurrency"]
            )
            _errorbar(ax, [p["concurrency"] for p in mine], [p.get(key) for p in mine], config)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("concurrency (requests in flight)")
        ax.set_ylabel("added latency (ms)")
        ax.set_title(f"{title}, median and range over repetitions")
        ax.legend()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def e2_plots(metrics: dict[str, Any], folder: Path) -> list[Path]:
    """TTFT against throughput and goodput against request rate, one line per workload."""
    out: list[Path] = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for workload, rows in sorted(metrics.get("workloads", {}).items()):
        rates = [r["rate"] for r in rows]
        tput = [r["output_tokens_per_s"] for r in rows]
        ttft = [r["ttft_p50_ms"] if r["ttft_p50_ms"] is not None else float("nan") for r in rows]
        axes[0].plot(tput, ttft, marker="o", label=workload, color=color_for(workload))
        axes[1].plot(
            rates,
            [r["goodput_per_s"] for r in rows],
            marker="o",
            label=workload,
            color=color_for(workload),
        )
    axes[0].set_xlabel("output throughput (tokens/s)")
    axes[0].set_ylabel("p50 time to first token (ms)")
    axes[1].set_xlabel("offered load (requests/s)")
    axes[1].set_ylabel("goodput (requests/s within targets)")
    for ax in axes:
        ax.legend()
    path = folder / "latency_throughput.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    out.append(path)
    return out


def e4_plot(metrics: dict[str, Any], path: Path) -> Path:
    """Speculative decoding's TPOT speedup against concurrency, one line per method."""
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    for method, rows in sorted(metrics.get("methods", {}).items()):
        if method == "none":
            continue
        ax.plot(
            [r["concurrency"] for r in rows],
            [r["speedup"] for r in rows],
            marker="o",
            label=method,
            color=color_for(method),
        )
    ax.axhline(1.0, color="#999999", linewidth=1)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("concurrency (requests in flight)")
    ax.set_ylabel("TPOT speedup over no drafts (x)")
    ax.legend()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def e3_plot(metrics: dict[str, Any], path: Path) -> Path:
    """A forest plot of each variant's quality difference from the reference, with its interval."""
    rows = metrics.get("differences", [])
    fig, ax = plt.subplots(figsize=(6, 0.6 * max(len(rows), 2) + 1), constrained_layout=True)
    for i, row in enumerate(rows):
        low, high = row["interval"]
        ax.errorbar(
            [row["difference"]],
            [i],
            xerr=[[row["difference"] - low], [high - row["difference"]]],
            fmt="o",
            color=color_for(row["variant"]),
            capsize=3,
        )
    ax.axvline(0.0, color="#999999", linewidth=1)
    ax.set_yticks(range(len(rows)), [f"{r['variant']} on {r['suite']}" for r in rows])
    ax.set_xlabel("acceptable share minus the reference's (percentage points / 100)")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def e9_plot(metrics: dict[str, Any], path: Path) -> Path:
    """Cost per request against utilization, local and hosted, with the break-even point."""
    curve = metrics.get("curve", [])
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    ax.plot(
        [c["utilization"] for c in curve],
        [c["local_usd"] for c in curve],
        label="local",
        color=color_for("local"),
    )
    ax.plot(
        [c["utilization"] for c in curve],
        [c["hosted_usd"] for c in curve],
        label="hosted",
        color=color_for("hosted"),
    )
    if metrics.get("break_even_utilization") is not None:
        ax.axvline(metrics["break_even_utilization"], color="#999999", linestyle="--", linewidth=1)
    ax.set_yscale("log")
    ax.set_xlabel("utilization of the local GPU (share of its capacity within targets)")
    ax.set_ylabel("cost per request (USD)")
    ax.legend()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def e8_plot(metrics: dict[str, Any], path: Path) -> Path:
    """Interactive p95 time to the first token and cost per request against load, per spillover policy."""
    rows = metrics.get("rows", [])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for variant in sorted({r["variant"] for r in rows}):
        mine = sorted((r for r in rows if r["variant"] == variant), key=lambda r: r["load"])
        loads = [r["load"] for r in mine]
        axes[0].plot(
            loads,
            [r["interactive_p95_ttft_ms"] or float("nan") for r in mine],
            marker="o",
            label=variant,
            color=color_for(variant),
        )
        axes[1].plot(
            loads,
            [r["cost_per_request_usd"] for r in mine],
            marker="o",
            label=variant,
            color=color_for(variant),
        )
    axes[0].axhline(metrics.get("target_ms", 1000.0), color="#999999", linestyle="--", linewidth=1)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("interactive p95 time to first token (ms)")
    axes[1].set_ylabel("cost per request (USD)")
    for ax in axes:
        ax.set_xlabel("offered load (times the local capacity)")
        ax.legend()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def e7_plot(
    metrics: dict[str, Any],
    path: Path,
    *,
    rate: str = "success_rate",
    cost: str = "cost_per_success_usd",
    labels: tuple[str, str] = ("cost per successful task (USD)", "task success rate"),
) -> Path:
    """A rate against the cost of each success, with the rate's interval, for each arm.

    AgentLoop's arms plot their success rate, and the replays of captured
    sessions plot how often they agreed with the answers the app accepted.
    """
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    # An arm that its budget stopped before its first task has no rate.
    rows = [row for row in metrics.get("arms", []) if row.get("tasks") != 0]
    looks = looks_for([row["arm"] for row in rows])
    for row, (color, mark) in zip(rows, looks, strict=True):
        value = row[rate]
        ax.errorbar(
            [row[cost] or 0.0],
            [value["value"]],
            # The interval's end can round a hair inside a perfect score, so the bars are clipped.
            yerr=[
                [max(0.0, value["value"] - value["low"])],
                [max(0.0, value["high"] - value["value"])],
            ],
            fmt=mark,
            capsize=4,
            color=color,
            label=row["arm"],
        )
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def e6_plot(metrics: dict[str, Any], path: Path) -> Path:
    """Cost per session for each caching variant, from no cache hints to every optimization."""
    rows = metrics.get("variants", [])
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    names = [r["variant"] for r in rows]
    ax.bar(
        names,
        [r["cost_per_session_usd"] for r in rows],
        color=[color_for(n) for n in names],
    )
    ax.set_ylabel("cost per session (USD)")
    ax.tick_params(axis="x", rotation=20)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
