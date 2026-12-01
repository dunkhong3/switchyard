"""Experiment E3, which measures what quantization costs in quality (design section 15.3).

One model is served in several forms, such as BF16, FP8, a 4-bit AWQ or
GPTQ checkpoint and a GGUF file on a CPU or a Mac, each under its own
catalog ID, and the eval harness runs the same suites on all of them. Every
variant is compared with the reference form on the same items, so the
difference in its acceptable share comes with a paired bootstrap interval
and McNemar's exact test, which only counts the items on which the two
disagree. Quality per dollar and per GPU-second follow when the hourly price
of each variant's GPU is given, where GPU time is the item's wall time.

The dry run compares the two fake models through the same pipeline, with
'fake/large' standing in for the reference and 'fake/small' for a smaller
form, so it shows the pipeline works and measures nothing about
quantization.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from switchyard.bench.plots import e3_plot
from switchyard.bench.publish import write_report
from switchyard.bench.runs import Run, environment
from switchyard.core.config import SwitchyardConfig
from switchyard.core.config_load import load_config
from switchyard.cost.catalog import load_catalog
from switchyard.evals.inprocess import in_process, smoke_config
from switchyard.evals.runner import Runner, RunSettings
from switchyard.evals.stats import mcnemar_exact, paired_bootstrap, wilson


@dataclass
class QuantizationSettings:
    reference: str = "local/qwen3.8-27b"
    variants: tuple[str, ...] = ()
    suites: tuple[str, ...] = ("smoke", "gsm8k", "ifeval", "bfcl", "extract_synth")
    config: str | None = None
    usd_per_hour: dict[str, float] = field(default_factory=lambda: dict[str, float]())
    dry_run: bool = False
    concurrency: int = 8
    root: Path = Path("results")

    @classmethod
    def dry(cls, **kw: Any) -> QuantizationSettings:
        base: dict[str, Any] = {
            "reference": "fake/large",
            "variants": ("fake/small",),
            "suites": ("smoke",),
            "dry_run": True,
        }
        return cls(**{**base, **kw})


def compare(
    cells: list[dict[str, Any]], reference: str, variants: tuple[str, ...]
) -> dict[str, Any]:
    """Each model's acceptable share per suite and each variant's paired difference from the reference."""
    scored = [c for c in cells if c.get("acceptable") is not None]
    shares: list[dict[str, Any]] = []
    differences: list[dict[str, Any]] = []
    for suite in sorted({c["suite"] for c in scored}):
        by_model: dict[str, dict[str, bool]] = {}
        seconds: dict[str, list[float]] = {}
        for c in scored:
            if c["suite"] == suite:
                by_model.setdefault(c["model"], {})[f"{c['item_id']}#{c['repeat']}"] = bool(
                    c["acceptable"]
                )
                seconds.setdefault(c["model"], []).append(float(c.get("total_ms") or 0.0) / 1000.0)
        for model, outcomes in sorted(by_model.items()):
            hits = sum(outcomes.values())
            interval = wilson(hits, len(outcomes))
            shares.append(
                {
                    "suite": suite,
                    "model": model,
                    "n": len(outcomes),
                    "acceptable": interval.estimate,
                    "interval": [interval.low, interval.high],
                    "seconds_per_item": statistics.mean(seconds[model]) if seconds[model] else None,
                }
            )
        ref = by_model.get(reference, {})
        for variant in variants:
            mine = by_model.get(variant, {})
            common = sorted(set(ref) & set(mine))
            if not common:
                continue
            a = [float(mine[k]) for k in common]
            b = [float(ref[k]) for k in common]
            boot = paired_bootstrap(a, b)
            differences.append(
                {
                    "suite": suite,
                    "variant": variant,
                    "items": len(common),
                    "difference": boot.estimate,
                    "interval": [boot.low, boot.high],
                    "mcnemar_p": mcnemar_exact([bool(x) for x in a], [bool(x) for x in b]),
                }
            )
    return {"shares": shares, "differences": differences}


def per_dollar(
    shares: list[dict[str, Any]], usd_per_hour: dict[str, float]
) -> list[dict[str, Any]]:
    """Acceptable answers per GPU-second and per dollar, where an item's GPU time is its wall time."""
    out: list[dict[str, Any]] = []
    for row in shares:
        seconds = row["seconds_per_item"]
        if not seconds:
            continue
        price = usd_per_hour.get(row["model"])
        out.append(
            {
                "suite": row["suite"],
                "model": row["model"],
                "acceptable_per_gpu_second": row["acceptable"] / seconds,
                "acceptable_per_usd": row["acceptable"] / (seconds * price / 3600.0)
                if price
                else None,
            }
        )
    return out


async def run_e3(settings: QuantizationSettings) -> dict[str, Any]:
    run = Run("e3", root=settings.root, settings={k: str(v) for k, v in settings.__dict__.items()})
    config: SwitchyardConfig = (
        smoke_config(run.folder / "fakes")
        if settings.dry_run
        else load_config(settings.config or "config/switchyard.yaml")
    )
    catalog = load_catalog(config.catalog)
    models = [settings.reference, *settings.variants]
    run_settings = RunSettings(
        suites=list(settings.suites),
        models=models,
        out_dir=run.folder / "evals",
        concurrency=settings.concurrency,
        cache_path=run.folder / "responses.sqlite",
        spend_path=run.folder / "spend.json",
        run_id=run.run_id,
    )
    async with in_process(config, catalog, {}) as client:
        result = await Runner(run_settings, config, catalog, client, {}).run()
    metrics = compare(list(result.cells), settings.reference, settings.variants)
    metrics["reference"] = settings.reference
    metrics["per_gpu_second"] = per_dollar(metrics["shares"], settings.usd_per_hour)
    if settings.dry_run:
        run.notes.append(
            "A dry run on the fake models, which checks the pipeline and measures nothing about quantization."
        )
    e3_plot(metrics, run.folder / "differences.png")
    summary = run.finish(
        "dry_run" if settings.dry_run else "measured", metrics, environment_=environment()
    )
    write_report(run.folder, summary)
    return summary
