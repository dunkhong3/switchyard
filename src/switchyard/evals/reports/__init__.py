"""Eval reports in Markdown, HTML and PNG (design section 14.6).

A report gives each model's acceptance rate on each suite and task with a
Wilson 95% interval, its mean cost and its median time, then compares the
models on the items they share with McNemar's exact test, adjusted with
Holm's method, and a paired bootstrap of the difference. For fake models
it also shows the planted skill and whether the interval contains it,
checked together for all groups with a Bonferroni correction, which keeps
the chance of any false alarm at 5%.
"""

from __future__ import annotations

import html
import json
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

from scipy import stats as sps

from switchyard.core.config import SwitchyardConfig
from switchyard.evals.stats import Interval, holm, mcnemar_exact, paired_bootstrap, wilson
from switchyard.providers.fake.profile import load_profile


@dataclass(frozen=True)
class Group:
    suite: str
    model: str
    task: str
    n: int
    accepted: int
    interval: Interval
    mean_cost_usd: float
    p50_ms: float | None
    planted: float | None = None
    planted_interval: Interval | None = None

    @property
    def contains_planted(self) -> bool | None:
        if self.planted is None or self.planted_interval is None:
            return None
        return self.planted_interval.contains(self.planted)


def load_cells(out_dir: Path) -> list[dict[str, Any]]:
    path = out_dir / "matrix.parquet"
    if path.exists():
        import pandas as pd

        frame: Any = pd.read_parquet(path)
        rows: list[dict[str, Any]] = frame.to_dict(orient="records")
        return rows
    return [
        json.loads(line)
        for line in (out_dir / "cells.jsonl").read_text().splitlines()
        if line.strip()
    ]


def planted_rates(config: SwitchyardConfig) -> dict[str, tuple[dict[str, float], float]]:
    """Each fake model's planted skills and its JSON error rate, from its profile."""
    out: dict[str, tuple[dict[str, float], float]] = {}
    for binding in config.models:
        provider = config.provider(binding.provider)
        if provider is None or provider.kind != "fake" or not provider.profile_file:
            continue
        profile = load_profile(provider.profile_file).models.get(binding.id)
        if profile is not None and binding.id not in out:
            out[binding.id] = (dict(profile.skills), profile.json_error_rate)
    return out


def _expected(cell: Mapping[str, Any], skills: tuple[dict[str, float], float]) -> float:
    table, json_errors = skills
    rate = table.get(str(cell["task"]), table.get("default", 0.5))
    return rate * (1.0 - json_errors) if cell.get("structured") else rate


def summarize(
    cells: Sequence[Mapping[str, Any]],
    planted: Mapping[str, tuple[dict[str, float], float]] | None = None,
    *,
    by_task: bool = True,
) -> list[Group]:
    scored = [
        c for c in cells if c.get("acceptable") is not None and not _missing(c.get("acceptable"))
    ]
    buckets: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for c in scored:
        buckets[(str(c["suite"]), str(c["model"]), str(c["task"]) if by_task else "all")].append(c)
    planted = planted or {}
    families = sum(1 for (_, model, _) in buckets if model in planted)
    z = float(sps.norm.ppf(1 - 0.05 / (2 * max(1, families))))
    groups: list[Group] = []
    for (suite, model, task), rows in sorted(buckets.items()):
        accepted = sum(1 for r in rows if bool(r["acceptable"]))
        times = [float(r["total_ms"]) for r in rows if not _missing(r.get("total_ms"))]
        expected = None
        if model in planted:
            expected = statistics.fmean(_expected(r, planted[model]) for r in rows)
        groups.append(
            Group(
                suite=suite,
                model=model,
                task=task,
                n=len(rows),
                accepted=accepted,
                interval=wilson(accepted, len(rows)),
                mean_cost_usd=statistics.fmean(float(r.get("cost_usd") or 0.0) for r in rows),
                p50_ms=statistics.median(times) if times else None,
                planted=expected,
                planted_interval=wilson(accepted, len(rows), z) if expected is not None else None,
            )
        )
    return groups


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and value != value)


@dataclass(frozen=True)
class Comparison:
    suite: str
    a: str
    b: str
    n: int
    difference: Interval
    p_value: float
    adjusted: float


def compare(cells: Sequence[Mapping[str, Any]]) -> list[Comparison]:
    """Every pair of models on the items both answered, with Holm-adjusted McNemar p-values."""
    by_suite: dict[str, dict[str, dict[tuple[str, int], bool]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for c in cells:
        if c.get("acceptable") is None or _missing(c.get("acceptable")):
            continue
        by_suite[str(c["suite"])][str(c["model"])][(str(c["item_id"]), int(c["repeat"]))] = bool(
            c["acceptable"]
        )
    raw: list[tuple[str, str, str, int, Interval, float]] = []
    for suite, models in sorted(by_suite.items()):
        for a, b in combinations(sorted(models), 2):
            shared = sorted(set(models[a]) & set(models[b]))
            if len(shared) < 2:
                continue
            xa = [models[a][k] for k in shared]
            xb = [models[b][k] for k in shared]
            diff = paired_bootstrap([float(v) for v in xa], [float(v) for v in xb], resamples=2_000)
            raw.append((suite, a, b, len(shared), diff, mcnemar_exact(xa, xb)))
    adjusted = holm([r[5] for r in raw])
    return [
        Comparison(s, a, b, n, d, p, adj)
        for (s, a, b, n, d, p), adj in zip(raw, adjusted, strict=True)
    ]


def _pct(i: Interval) -> str:
    return f"{i.estimate:.1%} [{i.low:.1%}, {i.high:.1%}]"


def markdown(
    groups: Sequence[Group], comparisons: Sequence[Comparison], meta: Mapping[str, Any]
) -> str:
    lines = [f"# Eval run {meta.get('run_id', '')}", ""]
    lines.append(
        f"Suites {', '.join(meta.get('settings', {}).get('suites', []))} on models "
        f"{', '.join(meta.get('settings', {}).get('models', []))}, with {meta.get('cells', 0)} cells, "
        f"${float(meta.get('spent_usd', 0.0)):.4f} of paid spend and {meta.get('refusals', 0)} refused calls."
    )
    for name, reason in sorted((meta.get("skipped_suites") or {}).items()):
        lines.append(f"Suite {name} was skipped because {reason}.")
    lines += [
        "",
        "| suite | model | task | n | acceptable (95% interval) | mean cost | p50 ms | planted | contains |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for g in groups:
        planted = f"{g.planted:.1%}" if g.planted is not None else ""
        contains = "" if g.contains_planted is None else ("yes" if g.contains_planted else "no")
        p50 = f"{g.p50_ms:.0f}" if g.p50_ms is not None else ""
        lines.append(
            f"| {g.suite} | {g.model} | {g.task} | {g.n} | {_pct(g.interval)} | ${g.mean_cost_usd:.6f} | {p50} | {planted} | {contains} |"
        )
    if comparisons:
        lines += [
            "",
            "| suite | a | b | items | a minus b (95% bootstrap) | McNemar p | Holm p |",
            "|---|---|---|---|---|---|---|",
        ]
        for c in comparisons:
            lines.append(
                f"| {c.suite} | {c.a} | {c.b} | {c.n} | {c.difference.estimate:+.1%} [{c.difference.low:+.1%}, {c.difference.high:+.1%}] | {c.p_value:.4f} | {c.adjusted:.4f} |"
            )
    return "\n".join(lines) + "\n"


def to_html(text: str) -> str:
    """The Markdown report as a plain HTML page, with its tables as tables."""
    body: list[str] = []
    rows: list[list[str]] = []

    def flush() -> None:
        if rows:
            head, *rest = rows
            body.append(
                "<table><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in head) + "</tr>"
            )
            body.extend(
                "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in rest
            )
            body.append("</table>")
            rows.clear()

    for line in text.splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if not all(set(c) <= {"-"} for c in cells):
                rows.append(cells)
            continue
        flush()
        if line.startswith("# "):
            body.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.strip():
            body.append(f"<p>{html.escape(line)}</p>")
    flush()
    style = "body{font-family:sans-serif;margin:2em}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px 8px}"
    return f"<!doctype html><html><head><meta charset='utf-8'><style>{style}</style></head><body>{''.join(body)}</body></html>\n"


def chart(groups: Sequence[Group], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [f"{g.model}\n{g.task}" for g in groups]
    means = [g.interval.estimate for g in groups]
    errors = [
        [m - g.interval.low for m, g in zip(means, groups, strict=True)],
        [g.interval.high - m for m, g in zip(means, groups, strict=True)],
    ]
    fig, ax = plt.subplots(figsize=(max(6.0, 0.6 * len(groups)), 4.0))
    ax.bar(range(len(groups)), means, yerr=errors, capsize=3, color="#4c78a8")
    for i, g in enumerate(groups):
        if g.planted is not None:
            ax.plot([i - 0.4, i + 0.4], [g.planted, g.planted], color="#e45756", linewidth=1.5)
    ax.set_xticks(range(len(groups)), labels, rotation=60, ha="right", fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("acceptable")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_report(
    out_dir: Path, config: SwitchyardConfig | None = None
) -> tuple[list[Group], list[Comparison]]:
    cells = load_cells(out_dir)
    meta: dict[str, Any] = (
        json.loads((out_dir / "run.json").read_text()) if (out_dir / "run.json").exists() else {}
    )
    planted = planted_rates(config) if config is not None else {}
    groups = summarize(cells, planted)
    comparisons = compare(cells)
    text = markdown(groups, comparisons, meta)
    (out_dir / "report.md").write_text(text)
    (out_dir / "report.html").write_text(to_html(text))
    if groups:
        chart(groups, out_dir / "report.png")
    return groups, comparisons
