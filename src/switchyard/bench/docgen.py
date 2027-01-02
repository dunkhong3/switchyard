"""Rendering the docs whose numbers all come from saved results (ADR 0031).

Each template in `docs/templates/` renders to one file, with every
placeholder filled from `facts.load` and the results tables of
`publish.readme_block` offered as the fact `blocks.results`. A rendered file
opens with a comment that names its template, and `render_all` with `check`
writes nothing and returns the files that differ from what their template
renders, which is what CI and a test check. The table of every arm of each
published run of E7 is offered too, as `blocks.<its folder>_arms`, and the
two charts of cost against quality, one for hard work alone and one for a
mix of easy and hard work, are generated the same way, from the saved
summaries of the runs that they show.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from switchyard.bench import facts as facts_mod
from switchyard.bench import publish
from switchyard.bench.charts import Point, cost_quality_svg

TEMPLATES = Path("docs/templates")
OUTPUTS: dict[str, Path] = {
    "README.md": Path("README.md"),
    "guide.md": Path("docs/guide.md"),
    "results.md": Path("docs/results.md"),
    "walkthrough.md": Path("docs/walkthrough.md"),
    "writeup.md": Path("docs/writeup.md"),
    # The notes of each release on GitHub, drawn from the same results as the write-up (ADR 0041).
    "release-notes-v1.0.0.md": Path("docs/release-notes/v1.0.0.md"),
    "release-notes-v1.1.0.md": Path("docs/release-notes/v1.1.0.md"),
    "release-notes-v1.2.0.md": Path("docs/release-notes/v1.2.0.md"),
    "release-notes-v1.2.1.md": Path("docs/release-notes/v1.2.1.md"),
    "release-notes-v1.3.0.md": Path("docs/release-notes/v1.3.0.md"),
}


# The two kinds of arm that E7 compares, in the order of the chart's legend.
ALONE, ROUTED = "one model alone", "routed between models"


def mixed_chart(results: Path) -> str | None:
    """The same chart for M32's test on a mix of easy and hard roles, which routing won."""
    title = "Single models and routing on a mix of easy and hard agent work"
    return e7_chart(results, "e7-m32", title)


def e7_chart(
    results: Path,
    folder: str = "e7",
    title: str = "Single models and routing on hard agent work alone",
) -> str | None:
    """Each E7 arm's cost per AgentLoop task against the share of tasks it solved, or, for a
    run over captured sessions alone, its cost per session against its agreement with the
    accepted answers. Arms that play one model alone carry its name and a mark of their own."""
    path = results / folder / "summary.json"
    if not path.exists():
        return None
    metrics: dict[str, Any] = json.loads(path.read_text())["metrics"]
    # Each arm's own count, because an arm the budget stopped early ran fewer tasks.
    solved = [
        Point(
            publish.model_name(model) if model else a["arm"],
            100 * a["cost_usd"] / a["tasks"],
            a["success_rate"]["value"],
            a["success_rate"]["low"],
            a["success_rate"]["high"],
            ALONE if model else ROUTED,
        )
        for a, model in ((a, publish.alone(a)) for a in metrics.get("arms") or [])
        if a.get("tasks") and a.get("cost_usd")
    ]
    if solved:
        return cost_quality_svg(
            solved,
            title,
            "cost per task in US cents, on a log scale",
            "share of tasks solved",
            groups=(ALONE, ROUTED),
        )
    arms: list[dict[str, Any]] = (metrics.get("captured") or {}).get("arms") or []
    points = [
        Point(
            a["arm"],
            a["cost_per_session_usd"],
            a["agreement_rate"]["value"],
            a["agreement_rate"]["low"],
            a["agreement_rate"]["high"],
        )
        for a in arms
        if a.get("cost_per_session_usd")
    ]
    if not points:
        return None
    return cost_quality_svg(
        points,
        "E7, routing arms on long-horizon-agents' sessions",
        "cost per session in USD, on a log scale",
        "agreement with the accepted answers",
    )


CHARTS: dict[Path, Callable[[Path], str | None]] = {
    Path("docs/assets/cost_quality.svg"): e7_chart,
    Path("docs/assets/mixed_work.svg"): mixed_chart,
}


def notice(template: str) -> str:
    return (
        f"<!-- Generated from docs/templates/{template} by `switchyard report docs`, "
        "so edit the template, never this file. -->\n"
    )


def mix_table(found: facts_mod.Facts) -> list[str]:
    """What routing saves against the best single model, by how much of the work is easy."""
    mixes = list(facts_mod.MIXES)
    easy = [f"{found[f'derived.mix.saved.{m}.easy']:.0%}" for m in mixes]
    saved = [f"{found[f'derived.mix.saved.{m}.saved']:.0%}" for m in mixes]
    return [
        "| Share of the work that is easy | " + " | ".join(easy) + " |",
        "|---|" + "---|" * len(mixes),
        "| Saved against GPT-6.1 Terra | " + " | ".join(saved) + " |",
    ]


def all_facts(root: Path = Path(".")) -> facts_mod.Facts:
    results = root / facts_mod.DOCS_RESULTS
    found = facts_mod.load(results)
    found["blocks.results"] = publish.readme_block(results).rstrip("\n")
    for path in sorted(results.glob("e7*/summary.json")):
        summary: dict[str, Any] = json.loads(path.read_text())
        if summary["metrics"].get("arms"):
            found[f"blocks.{path.parent.name}_arms"] = "\n".join(publish.arms_table(summary))
    if any(name.startswith("derived.mix.saved") for name in found):
        found["blocks.mix_saved"] = "\n".join(mix_table(found))
    for path in sorted(results.glob("*/summary.json")):
        summary = json.loads(path.read_text())
        if summary["experiment"] in ("new-install", "tau-bench") and "single" in summary["metrics"]:
            _, curve, _ = publish.new_install_tables(summary["metrics"])
            found[f"blocks.{path.parent.name}_curve"] = "\n".join(curve)
    return found


def render_all(root: Path = Path("."), check: bool = False) -> list[Path]:
    """Render every template, or with `check` only say which outputs differ from it."""
    found = all_facts(root)
    stale: list[Path] = []
    for name, target in OUTPUTS.items():
        template = root / TEMPLATES / name
        if not template.exists():
            continue
        text = notice(name) + facts_mod.render(template.read_text(), found)
        out = root / target
        if not out.exists() or out.read_text() != text:
            stale.append(target)
            if not check:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(text)
    for target, draw in CHARTS.items():
        svg = draw(root / facts_mod.DOCS_RESULTS)
        out = root / target
        if svg is not None and (not out.exists() or out.read_text() != svg):
            stale.append(target)
            if not check:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(svg)
    return stale
