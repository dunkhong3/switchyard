"""Experiment E3, which measures what quantization costs in quality (design section 15.3).

One model is served in several forms, one after another, and the eval harness runs the same
suites on all of them. A forms file under `deploy/forms/` names them and how each is served,
such as the published BF16 weights, the same weights that vLLM turns into FP8 as it loads
them, a 4-bit checkpoint and a GGUF file on llama.cpp, so a run starts its own servers and
needs no config of the machine's. Each form answers under a catalog ID of its own, the
model's with the form's name after an '@'.

Every form is compared with the first, the reference, on the same items, so the difference
in its acceptable share comes with a paired bootstrap interval and McNemar's exact test,
which only counts the items on which the two disagree. Each form has the GPU to itself, so
the time a suite took is GPU time, and it gives the acceptable answers per GPU-second and,
when the GPU's hourly price is given, per dollar. A form that cannot be downloaded or
started, or that answers nothing, is left out with the reason, because the others are worth
measuring without it, while a reference that fails stops the run.

The dry run serves the two fake models through the same pipeline, with 'fake/large' standing
in for the reference and 'fake/small' for a smaller form, so it shows the pipeline works and
measures nothing about quantization.
"""

from __future__ import annotations

import copy
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

from switchyard.bench.gateway_bench import free_port
from switchyard.bench.plots import e3_plot
from switchyard.bench.publish import write_report
from switchyard.bench.runs import Run, environment
from switchyard.bench.served import (
    CATALOG,
    START_TIMEOUT_S,
    Answering,
    Served,
    catalog_entries,
    gateway_config,
    run_catalog,
    written,
)
from switchyard.bench.serving import FAKE_PROFILE
from switchyard.cost.catalog import load_catalog
from switchyard.evals.inprocess import in_process
from switchyard.evals.runner import Runner, RunSettings
from switchyard.evals.stats import mcnemar_exact, paired_bootstrap, wilson
from switchyard.evals.suites import Suite, build, load_suites
from switchyard.local import launcher

FORMS = Path("deploy/forms/gemma-4-e4b.yaml")
PROVIDER = "form"


@dataclass
class QuantizationSettings:
    forms: Path = FORMS
    suites: tuple[str, ...] = ("smoke", "gsm8k", "ifeval", "bfcl", "extract_synth")
    usd_per_hour: float | None = None
    dry_run: bool = False
    concurrency: int = 8
    start_timeout_s: float = START_TIMEOUT_S
    root: Path = Path("results")
    catalog: Path = CATALOG

    @classmethod
    def dry(cls, **kw: Any) -> QuantizationSettings:
        return cls(**{"suites": ("smoke",), "dry_run": True, **kw})


@dataclass(frozen=True)
class Form:
    """One form of the model, with the catalog ID it answers under and how it is served."""

    name: str
    model: str
    server: dict[str, Any]

    @property
    def window(self) -> int | None:
        """The context of one request, which llama.cpp gives as the sum over its sequences."""
        if self.server.get("server") == "llamacpp":
            return int(self.server["context"]) // int(self.server.get("parallel", 1))
        size = self.server.get("max_model_len")
        return int(size) if size else None

    @property
    def answering(self) -> Answering:
        return Answering(self.model, launcher.render(self.server).model, self.window)


def read_forms(path: Path) -> tuple[str, list[Form]]:
    """The catalog ID of the model that a forms file is about, and its forms, reference first."""
    raw = cast(dict[str, Any], yaml.safe_load(path.read_text()))
    base = str(raw["base"])
    servers = launcher.load_profile(path).servers
    return base, [Form(name, f"{base}@{name}", server) for name, server in servers.items()]


def fake_forms() -> list[Form]:
    """The two fake models, each on a server of its own, as a dry run's forms."""
    names = {"reference": "fake/large", "smaller": "fake/small"}
    fake = {"server": "fake", "profile_file": str(FAKE_PROFILE), "time_scale": 0.02}
    return [
        Form(name, model, {**fake, "port": free_port(), "name": model})
        for name, model in names.items()
    ]


def form_entries(base: str, forms: list[Form], catalog: Path, run_id: str) -> list[dict[str, Any]]:
    """A catalog entry for each form, which is the model's own under the form's ID."""
    found = next((e for e in catalog_entries(catalog) if e["model"] == base), None)
    if found is None:
        raise ValueError(f"{base} is not in {catalog}")
    note = "form of {base} that run {run_id} of E3 serves (ADR 0042)"
    return [
        {
            **copy.deepcopy(found),
            "model": f.model,
            "notes": f"the '{f.name}' {note.format(base=base, run_id=run_id)}",
        }
        for f in forms
    ]


def suites_for(names: tuple[str, ...], folder: Path) -> tuple[dict[str, Suite], dict[str, str]]:
    """Each suite with its items written down once, so every form answers the same ones and no
    download counts as GPU time, and the suites that cannot be built here, with the reason."""
    known = load_suites()
    ready: dict[str, Suite] = {}
    skipped: dict[str, str] = {}
    for name in names:
        built = build(known[name]) if name in known else None
        if isinstance(built, list):
            ready[name] = written(known[name], name, built, folder)
        else:
            skipped[name] = built.reason if built is not None else "no such suite"
    return ready, skipped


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


def per_gpu(
    shares: list[dict[str, Any]],
    seconds: dict[tuple[str, str], float],
    usd_per_hour: float | None,
) -> list[dict[str, Any]]:
    """Acceptable answers per GPU-second and per dollar, from how long each suite kept its
    form's server busy."""
    out: list[dict[str, Any]] = []
    for row in shares:
        busy = seconds.get((row["model"], row["suite"]))
        if not busy:
            continue
        rate = row["acceptable"] * row["n"] / busy
        out.append(
            {
                "suite": row["suite"],
                "model": row["model"],
                "gpu_seconds": round(busy, 3),
                "acceptable_per_gpu_second": rate,
                "acceptable_per_usd": rate * 3600.0 / usd_per_hour if usd_per_hour else None,
            }
        )
    return out


async def answer(
    form: Form,
    served: Served,
    suites: dict[str, Suite],
    catalog: Path,
    settings: QuantizationSettings,
    run_id: str,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], float]]:
    """A form's scored answers to every suite, and how long each suite took."""
    folder = served.folder
    config = gateway_config(
        folder, PROVIDER, served, catalog, [form.answering], fake=settings.dry_run
    )
    loaded = load_catalog(catalog)
    cells: list[dict[str, Any]] = []
    seconds: dict[tuple[str, str], float] = {}
    async with in_process(config, loaded, {}) as client:
        for name, suite in suites.items():
            run_settings = RunSettings(
                suites=[name],
                models=[form.model],
                out_dir=folder / "evals" / name,
                concurrency=settings.concurrency,
                cache_path=folder / "responses.sqlite",
                spend_path=folder / "spend.json",
                run_id=f"{run_id}-{form.name}",
                extra_suites={name: suite},
            )
            began = time.perf_counter()
            result = await Runner(run_settings, config, loaded, client, {}).run()
            seconds[form.model, name] = time.perf_counter() - began
            cells += result.cells
    return cells, seconds


async def measured(
    form: Form,
    served: Served,
    suites: dict[str, Suite],
    catalog: Path,
    settings: QuantizationSettings,
    run_id: str,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], float]]:
    """What `answer` gives for a form whose server is started for it and stopped after it."""
    served.start(settings.start_timeout_s)
    try:
        cells, seconds = await answer(form, served, suites, catalog, settings, run_id)
    finally:
        served.stop()
    failed = [str(c["error"]) for c in cells if "error" in c]
    if len(failed) == len(cells):
        raise RuntimeError(f"no request was answered: {failed[0] if failed else 'none was sent'}")
    return cells, seconds


async def run_e3(settings: QuantizationSettings) -> dict[str, Any]:
    run = Run("e3", root=settings.root, settings={k: str(v) for k, v in settings.__dict__.items()})
    if settings.dry_run:
        forms, entries = fake_forms(), list[dict[str, Any]]()
    else:
        base, forms = read_forms(settings.forms)
        entries = form_entries(base, forms, settings.catalog, run.run_id)
    catalog = run_catalog(run.folder, settings.catalog, entries)
    suites, skipped = suites_for(settings.suites, run.folder / "items")
    reference = forms[0]
    cells: list[dict[str, Any]] = []
    seconds: dict[tuple[str, str], float] = {}
    errors: dict[str, int] = {}
    left_out: dict[str, str] = {}
    for form in forms:
        served = Served(form.name, form.server, run.folder / form.name)
        served.folder.mkdir(parents=True)
        try:
            mine, took = await measured(form, served, suites, catalog, settings, run.run_id)
        except Exception as exc:  # a download that breaks off raises the HTTP client's own errors
            why = str(exc) or type(exc).__name__
            if form is reference:
                raise RuntimeError(
                    f"the reference form {form.model} could not be measured: {why}"
                ) from exc
            left_out[form.model] = why
            continue
        cells += mine
        seconds |= took
        errors[form.model] = sum("error" in c for c in mine)
    variants = tuple(f.model for f in forms[1:] if f.model not in left_out)
    if not variants:
        raise RuntimeError(f"only the reference form could be measured: {left_out}")
    metrics = compare(cells, reference.model, variants)
    metrics |= {
        "reference": reference.model,
        "per_gpu_second": per_gpu(metrics["shares"], seconds, settings.usd_per_hour),
        "errors": errors,
        "left_out": left_out,
        "skipped_suites": skipped,
    }
    run.notes += [f"{model} was left out, because {why}" for model, why in left_out.items()]
    run.notes += [f"The suite {name} was skipped, because {why}" for name, why in skipped.items()]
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
