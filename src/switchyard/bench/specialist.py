"""The specialist of M17, a LoRA adapter for one family of prompts trained on the local model's own verified answers (M29).

M17 asks for a cheaper local specialist for one high-volume family of
prompts, trained without any API model's output, and `make gpu-all` runs it
after E9 in four steps on the machine's GPU. A family's items are split into
a training part and a held-out part by a hash of each item's ID, so the split
never depends on order or machine. vLLM serves the base model that the deploy
profile's `specialist` block names, and the eval runner has it answer every
training item a few times at a temperature above zero and keeps only the
answers that pass the family's own scorer, which are verified answers in the
sense of design section 16.6. The script `switchyard/training/lora_train.py`
then fine-tunes a LoRA adapter on them with PEFT and TRL, in an environment of
its own under `var/train/` that holds a CUDA build of torch. vLLM serves the
base and the adapter side by side, and the runner scores both on the held-out
items, so the adapter is compared with its own base on questions that neither
trained on, item by item with McNemar's exact test and each with a Wilson
interval. Last, an adapter that is not worse than its base is registered as
`<base>+<adapter>`, with its base's prices and the quality it measured on its
family, in the catalog and in the config, so the router can choose it
whenever `switchyard fleet up <profile> --role specialist` serves it.

A dry run, which CI runs, sends the same steps to the fake server, writes a
stand-in adapter in place of training, and lets the fake server answer for
the adapter as the stronger fake model, so the pipeline is checked in seconds
while nothing is trained, registered or measured.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import yaml

from switchyard.bench.gateway_bench import free_port
from switchyard.bench.publish import write_report
from switchyard.bench.quantization import compare
from switchyard.bench.runs import Run, environment
from switchyard.bench.serving import FAKE_PROFILE
from switchyard.core.config import SwitchyardConfig
from switchyard.core.config_load import parse_config
from switchyard.cost.catalog import load_catalog
from switchyard.evals.inprocess import in_process
from switchyard.evals.runner import Runner, RunSettings
from switchyard.evals.suites import Item, SampleSpec, Suite, build, load_suites
from switchyard.local import launcher

TRAIN_ENV = Path("var/train")
TRAIN_SCRIPT = Path(__file__).resolve().parents[1] / "training" / "lora_train.py"
CATALOG = Path("catalog/models.yaml")
CONFIG = Path("config/switchyard.yaml")
PROVIDER = "vllm-specialist"


@dataclass
class SpecialistSettings:
    profile: str = "gpu-24g"
    samples: int = 4
    temperature: float = 0.8
    holdout: float = 0.3
    items: int | None = None
    rank: int = 16
    alpha: int = 32
    learning_rate: float = 2e-4
    epochs: float = 2.0
    max_steps: int = -1
    # Sixteen answers a step, two at a time, so the base's 16 GB in BF16 trains on a 24 GB GPU.
    batch_size: int = 2
    grad_accum: int = 8
    max_length: int = 2048
    seed: int = 0
    concurrency: int = 16
    usd_per_hour: float | None = None
    start_timeout_s: float = 900.0
    dry_run: bool = False
    register: bool = True
    root: Path = Path("results")
    catalog: Path = CATALOG
    config: Path = CONFIG

    @classmethod
    def dry(cls, **kw: Any) -> SpecialistSettings:
        """Short settings for a dry run, which registers nothing."""
        base: dict[str, Any] = {"dry_run": True, "items": 40, "samples": 2, "register": False}
        return cls(**{**base, **kw})


@dataclass(frozen=True)
class Spec:
    """What the specialist is: its base, its family, its adapter and how the base is served."""

    base: str
    family: str
    adapter: str
    block: dict[str, Any]
    hf_model: str
    revision: str | None
    upstream: str
    # The name the server answers the adapter under, which is the fake server's stronger
    # model in a dry run.
    adapter_upstream: str
    window: int | None = None

    @property
    def model(self) -> str:
        """The adapter's catalog ID, such as `local/gemma-4-e4b+extract`."""
        return f"{self.base}+{self.adapter}"


def spec_for(settings: SpecialistSettings) -> Spec:
    """The profile's specialist, or in a dry run the fake server standing in for its base."""
    if settings.dry_run:
        fake = {
            "base": "fake/small",
            "family": "extract_synth",
            "adapter": "extract",
            "server": "fake",
            "profile_file": str(FAKE_PROFILE),
            "port": free_port(),
            "time_scale": 0.02,
            "name": "fake",
        }
        return Spec(
            "fake/small",
            "extract_synth",
            "extract",
            fake,
            "fake/small",
            None,
            "fake/small",
            "fake/large",
        )
    path = launcher.find_profile(settings.profile)
    block = launcher.specialist_block(path)
    if block is None:
        raise ValueError(f"{path} names no specialist, so it has no base to fine-tune")
    upstream = str(block.get("served_model_name") or block["model"])
    window = block.get("max_model_len")
    return Spec(
        str(block["base"]),
        str(block["family"]),
        str(block["adapter"]),
        block,
        str(block["model"]),
        block.get("revision"),
        upstream,
        str(block["adapter"]),
        int(window) if window else None,
    )


def split(items: list[Item], holdout: float, seed: int) -> tuple[list[Item], list[Item]]:
    """The training items and the held-out items, by a hash of each ID, so the same item
    always falls on the same side whatever the order or the machine."""
    train: list[Item] = []
    held: list[Item] = []
    for item in items:
        digest = hashlib.sha256(f"{seed}:{item.id}".encode()).digest()
        share = int.from_bytes(digest[:8], "big") / 2**64
        (held if share < holdout else train).append(item)
    return train, held


def part(family: Suite, name: str, items: list[Item], folder: Path, temperature: float) -> Suite:
    """A suite of some of a family's items, which the eval runner reads from a file."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.jsonl"
    path.write_text("".join(json.dumps(i.model_dump(mode="json")) + "\n" for i in items))
    params = {**family.params, "temperature": temperature}
    return family.model_copy(
        update={
            "name": name,
            "source": {"jsonl": str(path)},
            "builder": "items",
            "sample": SampleSpec(),
            "params": params,
        }
    )


def verified(cells: list[dict[str, Any]], items: list[Item]) -> list[dict[str, Any]]:
    """Each distinct answer that passed its item's scorer, as the item's messages and the answer."""
    by_id = {i.id: i for i in items}
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []
    for cell in sorted(cells, key=lambda c: (str(c["item_id"]), int(c["repeat"]))):
        text = str(cell.get("text") or "")
        key = (str(cell["item_id"]), text)
        if cell.get("acceptable") is not True or not text or key in seen or key[0] not in by_id:
            continue
        seen.add(key)
        out.append({"id": key[0], "messages": by_id[key[0]].messages, "completion": text})
    return out


def write_pairs(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    return path


def catalog_entries(path: Path) -> list[dict[str, Any]]:
    raw: Any = yaml.safe_load(path.read_text()) or []
    return cast(list[dict[str, Any]], raw)


def adapter_entry(
    spec: Spec, base_entry: dict[str, Any], task: str, share: float | None, run_id: str
) -> dict[str, Any]:
    """The adapter's catalog entry, which is its base's with the quality it measured on its family."""
    entry = copy.deepcopy(base_entry)
    entry["model"] = spec.model
    entry["as_of"] = datetime.now(UTC).date().isoformat()
    # A fake's entry must stay synthetic, so a dry run's adapter keeps its base's source.
    if base_entry.get("source") != "synthetic":
        entry["source"] = f"the specialist run {run_id} of M17 (M29)"
    entry["notes"] = (
        f"a LoRA adapter on {spec.base} for the {spec.family} family, trained in run {run_id}, "
        "which vLLM serves beside its base (ADR 0039)"
    )
    if share is not None:
        prior = dict(cast(dict[str, Any], entry.get("quality_prior") or {}))
        prior[task] = round(share, 3)
        entry["quality_prior"] = prior
    return entry


def run_catalog(folder: Path, source: Path, extra: list[dict[str, Any]]) -> Path:
    """The catalog the run's gateway reads, which is the real one with the adapter added."""
    entries = [e for e in catalog_entries(source) if e["model"] not in {x["model"] for x in extra}]
    path = folder / "catalog.yaml"
    path.write_text(yaml.safe_dump([*entries, *extra], sort_keys=False))
    return path


def gateway_config(
    folder: Path, spec: Spec, url: str, catalog: Path, *, adapter: bool, fake: bool
) -> SwitchyardConfig:
    """A gateway whose only backend is the specialist's server, for the eval runner."""
    sized = {"overrides": {"context_window": spec.window}} if spec.window else {}
    models = [{"id": spec.base, "provider": PROVIDER, "upstream": spec.upstream, **sized}]
    if adapter:
        models.append(
            {"id": spec.model, "provider": PROVIDER, "upstream": spec.adapter_upstream, **sized}
        )
    raw: dict[str, Any] = {
        "version": 1,
        "seed": 1234,
        "auth": {"mode": "none"},
        "storage": {"db_url": f"sqlite+aiosqlite:///{folder / 'gateway.db'}"},
        "telemetry": {"logging": {"level": "warning", "file": None}},
        "catalog": str(catalog),
        "providers": [
            {
                "id": PROVIDER,
                "kind": "openai_compat",
                "profile": "vllm",
                "base_url": url,
                # vLLM asks for this key when its environment holds one, so we send the same.
                "api_key": "${env:VLLM_API_KEY:-}",
                "local": True,
                # Only a fake reads the eval metadata, which tells it each item's gold answer.
                "pass_eval_metadata": fake,
            }
        ],
        "models": models,
        "apps": {
            "default": {},
            "eval": {
                "cache": {"exact": False, "semantic": False},
                "loop_guard": False,
                "limits": {"rpm": None, "tpm": None, "concurrent": None},
                "budgets": [],
            },
        },
        "router": {"embedder": {"model": "hash"}, "artifacts_dir": str(folder / "artifacts")},
        "evals": {"judge_audit_rate": 0.0},
    }
    return parse_config(raw, env=dict(os.environ))


@dataclass
class Served:
    """A server the run starts and stops, with how long it was up, which is GPU time."""

    name: str
    server: dict[str, Any]
    folder: Path
    seconds: float = 0.0
    started: float = field(default=0.0)

    @property
    def url(self) -> str:
        host = str(self.server.get("host", "127.0.0.1"))
        return f"http://{host}:{int(self.server.get('port', 8002))}/v1"

    def start(self, timeout_s: float) -> None:
        command = launcher.render(self.server)
        if command.server == "vllm":
            launcher.validate_vllm(command)
        launcher.up(
            self.name,
            command,
            timeout_s=timeout_s,
            logs=self.folder / "logs",
            fleet_file=self.folder / "fleet.json",
        )
        self.started = time.perf_counter()

    def stop(self) -> None:
        launcher.down(self.name, grace_s=30, fleet_file=self.folder / "fleet.json")
        self.seconds += time.perf_counter() - self.started


async def answers(
    settings: SpecialistSettings,
    spec: Spec,
    served: Served,
    suite: Suite,
    models: list[str],
    *,
    repeats: int,
    folder: Path,
    catalog: Path,
    run_id: str,
) -> list[dict[str, Any]]:
    """Every answer the served models gave to a suite, scored by its own scorer."""
    config = gateway_config(
        folder, spec, served.url, catalog, adapter=spec.model in models, fake=settings.dry_run
    )
    run_settings = RunSettings(
        suites=[suite.name],
        models=models,
        out_dir=folder / "evals",
        repeats=repeats,
        concurrency=settings.concurrency,
        cache_path=folder / "responses.sqlite",
        spend_path=folder / "spend.json",
        run_id=run_id,
        extra_suites={suite.name: suite},
    )
    served.start(settings.start_timeout_s)
    try:
        async with in_process(config, load_catalog(catalog), {}) as client:
            result = await Runner(run_settings, config, load_catalog(catalog), client, {}).run()
    finally:
        served.stop()
    return list(result.cells)


def train(
    settings: SpecialistSettings, spec: Spec, data: Path, out: Path
) -> tuple[Path, dict[str, Any]]:
    """Fine-tune the adapter in the training environment, or write a stand-in in a dry run."""
    adapter = out / "adapter"
    if settings.dry_run:
        adapter.mkdir(parents=True, exist_ok=True)
        rows = sum(1 for line in data.read_text().splitlines() if line.strip())
        stand_in = {"stand_in": True, "base_model_name_or_path": spec.hf_model, "r": settings.rank}
        (adapter / "adapter_config.json").write_text(json.dumps(stand_in, indent=2) + "\n")
        report: dict[str, Any] = {"rows": rows, "steps": 0, "seconds": 0.0, "dry_run": True}
        (out / "train.json").write_text(json.dumps(report, indent=2) + "\n")
        return adapter, report
    python = TRAIN_ENV / "bin" / "python"
    if not python.exists():
        raise RuntimeError(
            f"the training environment {TRAIN_ENV} is missing, and `make gpu-all` sets it up"
        )
    argv = [
        str(python),
        str(TRAIN_SCRIPT),
        "--base",
        spec.hf_model,
        *(["--revision", spec.revision] if spec.revision else []),
        "--data",
        str(data),
        "--out",
        str(out),
        "--rank",
        str(settings.rank),
        "--alpha",
        str(settings.alpha),
        "--learning-rate",
        str(settings.learning_rate),
        "--epochs",
        str(settings.epochs),
        "--max-steps",
        str(settings.max_steps),
        "--batch-size",
        str(settings.batch_size),
        "--grad-accum",
        str(settings.grad_accum),
        "--max-length",
        str(settings.max_length),
        "--seed",
        str(settings.seed),
    ]
    done = subprocess.run(argv, capture_output=True, text=True, check=False)
    (out / "train.log").write_text(done.stdout + done.stderr)
    if done.returncode != 0:
        tail = (done.stderr or done.stdout).strip().splitlines()[-1:] or ["no output"]
        raise RuntimeError(f"training failed: {tail[0]}")
    return adapter, json.loads((out / "train.json").read_text())


def register(
    spec: Spec, entry: dict[str, Any], catalog: Path, config: Path, adapter: Path
) -> list[str]:
    """Add the adapter to the catalog and its server to the config, and say what changed.

    The catalog gets the entry at its end, and the config gets a provider for
    the specialist's server and a binding for the adapter, each written as
    text after its section's heading, so the config's own comments survive.
    """
    changed: list[str] = []
    found = {e["model"] for e in catalog_entries(catalog)}
    if spec.model not in found:
        block = yaml.safe_dump([entry], sort_keys=False, width=1000)
        catalog.write_text(
            catalog.read_text().rstrip("\n")
            + f"\n\n# The specialist of M17, which `switchyard bench specialist` added.\n{block}"
        )
        changed.append(str(catalog))
    if config.exists():
        text = config.read_text()
        lines = text.split("\n")
        port = int(spec.block.get("port", 8002))
        host = str(spec.block.get("host", "127.0.0.1"))
        provider = [
            f"- id: {PROVIDER}",
            "  kind: openai_compat",
            "  profile: vllm",
            f"  base_url: http://{host}:{port}/v1",
            "  api_key: ${env:VLLM_API_KEY:-}",
            "  local: true",
        ]
        binding = [f"- id: {spec.model}", f"  provider: {PROVIDER}", f"  upstream: {spec.adapter}"]
        if spec.window:
            binding += ["  overrides:", f"    context_window: {spec.window}"]
        if f"id: {PROVIDER}" not in text and "providers:" in lines:
            at = lines.index("providers:") + 1
            lines[at:at] = provider
        if f"id: {spec.model}" not in text and "models:" in lines:
            at = lines.index("models:") + 1
            lines[at:at] = binding
        new = "\n".join(lines)
        if new != text:
            config.write_text(new)
            changed.append(str(config))
    target = launcher.ADAPTERS_DIR / spec.adapter
    if adapter.resolve() != target.resolve():
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(adapter, target)
        changed.append(str(target))
    return changed


async def run_specialist(settings: SpecialistSettings) -> dict[str, Any]:
    run = Run(
        "m17",
        root=settings.root,
        settings={k: str(v) for k, v in asdict(settings).items()},
    )
    spec = spec_for(settings)
    family = load_suites()[spec.family]
    built = build(family)
    if not isinstance(built, list):
        raise RuntimeError(f"{spec.family} cannot be built here: {built.reason}")
    items = built[: settings.items] if settings.items else built
    train_items, held_items = split(items, settings.holdout, settings.seed)
    folder = run.folder
    catalog = run_catalog(folder, settings.catalog, [])
    began = time.perf_counter()

    sampling = Served("specialist-base", launcher.specialist_server(spec.block, None), folder)
    train_suite = part(family, "m17-train", train_items, folder / "items", settings.temperature)
    sampled = await answers(
        settings,
        spec,
        sampling,
        train_suite,
        [spec.base],
        repeats=settings.samples,
        folder=folder / "sample",
        catalog=catalog,
        run_id=f"{run.run_id}-sample",
    )
    rows = verified(sampled, train_items)
    data = write_pairs(folder / "train" / "pairs.jsonl", rows)
    adapter, trained = train(settings, spec, data, folder / "train")

    task = family.task
    entries = {e["model"]: e for e in catalog_entries(settings.catalog)}
    base_entry = entries.get(spec.base)
    if base_entry is None:
        raise RuntimeError(f"{spec.base} is not in {settings.catalog}")
    provisional = adapter_entry(spec, base_entry, task, None, run.run_id)
    catalog = run_catalog(folder, settings.catalog, [provisional])
    serving = Served(
        "specialist-lora",
        launcher.specialist_server(spec.block, adapter, settings.rank),
        folder,
    )
    held_suite = part(
        family,
        "m17-heldout",
        held_items,
        folder / "items",
        float(family.params.get("temperature", 0)),
    )
    scored = await answers(
        settings,
        spec,
        serving,
        held_suite,
        [spec.base, spec.model],
        repeats=1,
        folder=folder / "heldout",
        catalog=catalog,
        run_id=f"{run.run_id}-heldout",
    )
    compared = compare(scored, spec.base, (spec.model,))
    shares = {s["model"]: s for s in compared["shares"]}
    mine = shares.get(spec.model, {}).get("acceptable")
    theirs = shares.get(spec.base, {}).get("acceptable")
    gpu_seconds = sampling.seconds + serving.seconds + float(trained.get("seconds") or 0.0)
    metrics: dict[str, Any] = {
        "base": spec.base,
        "adapter": spec.model,
        "family": spec.family,
        "task": task,
        "items": {"all": len(items), "train": len(train_items), "heldout": len(held_items)},
        "sampled": len([c for c in sampled if c.get("acceptable") is not None]),
        "verified": len(rows),
        "verified_items": len({r["id"] for r in rows}),
        "training": trained,
        **compared,
        "gpu_hours": round(gpu_seconds / 3600.0, 4),
        "wall_hours": round((time.perf_counter() - began) / 3600.0, 4),
    }
    if settings.usd_per_hour is not None:
        metrics["cost_usd"] = round(gpu_seconds / 3600.0 * settings.usd_per_hour, 4)
    better = mine is not None and theirs is not None and mine >= theirs
    entry = adapter_entry(spec, base_entry, task, mine, run.run_id)
    (folder / "catalog_entry.yaml").write_text(yaml.safe_dump([entry], sort_keys=False))
    if settings.dry_run:
        metrics["registered"] = {"done": False, "why": "a dry run registers nothing"}
    elif not settings.register:
        metrics["registered"] = {"done": False, "why": "the run was told not to register"}
    elif not better:
        why = "the adapter did worse than its base on the held-out items"
        metrics["registered"] = {"done": False, "why": why}
    else:
        changed = register(spec, entry, settings.catalog, settings.config, adapter)
        metrics["registered"] = {"done": True, "model": spec.model, "changed": changed}
    if settings.dry_run:
        run.notes.append(
            "A dry run on the fake server, with a stand-in adapter that the fake answers for as "
            "its stronger model, which checks the pipeline and measures nothing."
        )
    summary = run.finish(
        "dry_run" if settings.dry_run else "measured", metrics, environment_=environment()
    )
    write_report(run.folder, summary)
    return summary
