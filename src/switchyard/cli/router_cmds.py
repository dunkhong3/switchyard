"""`switchyard router bootstrap`, `router train` and `router eval`, and `switchyard eval synth` (design sections 14.7 and 14.11)."""

from __future__ import annotations

import asyncio
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import typer

from switchyard.cli.eval_cmds import eval_app, in_process
from switchyard.cli.runtime import load_all
from switchyard.evals import router_eval
from switchyard.evals.reports import load_cells
from switchyard.evals.suites import Item, Skipped, build, load_suites
from switchyard.evals.synth.families import FAMILIES, write_family
from switchyard.routing.embed import make_embedder
from switchyard.routing.predictors import artifacts
from switchyard.routing.predictors.learned import KINDS, load_predictor
from switchyard.routing.predictors.prior import PriorPredictor
from switchyard.training import router_train as rt
from switchyard.training.bootstrap import BootstrapSettings, bootstrap

router_app = typer.Typer(help="Train, evaluate and bootstrap routers.", no_args_is_help=True)


def _split(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


FINISHED = "finished"


def run_folder(root: Path, *, fresh: bool, now: datetime) -> Path:
    """The newest unfinished bootstrap folder, so a stopped run resumes from its cached answers,
    or a new one when every run finished or `fresh` asks for one (design section 14.11)."""
    if not fresh and root.exists():
        runs = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name)
        if runs and not (runs[-1] / FINISHED).exists():
            return runs[-1]
    return root / now.strftime("%Y%m%dT%H%M%SZ")


@router_app.command("bootstrap")
def bootstrap_cmd(
    items_per_family: int | None = typer.Option(None, "--items-per-family"),
    families: str = typer.Option(",".join(FAMILIES), "--families"),
    grow: str | None = typer.Option(
        None,
        "--grow",
        help="Comma-separated families whose paid rounds may buy new answers, every family by "
        "default, while the rest reuse the answers already cached",
    ),
    max_usd: float | None = typer.Option(
        None, "--max-usd", help="Cap on paid spend, at most the config's."
    ),
    results: Path = typer.Option(Path("docs/results/bootstrap"), "--results"),
    no_promote: bool = typer.Option(False, "--no-promote"),
    structure: bool = typer.Option(
        False, "--structure", help="Let the parametric predictors read the request's structure"
    ),
    fresh: bool = typer.Option(False, "--fresh", help="Start over instead of resuming"),
    models: str | None = typer.Option(
        None, "--models", help="Comma-separated models to run, every enabled model if left out."
    ),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Generate the synthetic families, run them, train every predictor and promote the winner if it passes.

    A stopped run resumes where it stopped, in the newest unfinished run
    folder, and every run keeps its answers in the eval response cache, so no
    answer is paid for twice. A model left out of `--models` answers nothing,
    so the router keeps its catalog prior for it.
    """
    cfg, catalog = load_all(config)
    chosen = _split(models) if models is not None else None
    if chosen is not None:
        unknown = sorted(set(chosen) - {b.id for b in cfg.models if b.enabled})
        if unknown:
            raise typer.BadParameter(
                f"not an enabled model in the config: {', '.join(unknown)}", param_hint="--models"
            )
    boot = cfg.evals.bootstrap
    cap = min(boot.max_usd, max_usd) if max_usd is not None else boot.max_usd
    folder = run_folder(
        Path(cfg.evals.results_dir) / "bootstrap", fresh=fresh, now=datetime.now(UTC)
    )
    settings = BootstrapSettings(
        out_dir=folder,
        cache_path=Path(cfg.evals.response_cache),
        artifacts_root=Path(cfg.router.artifacts_dir),
        results_dir=results,
        families=_split(families),
        items_per_family=items_per_family or boot.items_per_family,
        pilot_items=boot.pilot_items,
        ece_max_unseen=boot.ece_max_unseen,
        seed=cfg.seed,
        max_usd=cap,
        models=chosen,
        grow=_split(grow) if grow is not None else None,
        promote=not no_promote,
        structure=structure,
    )

    async def run() -> Any:
        async with in_process(cfg, catalog, dict(os.environ)) as client:
            return await bootstrap(settings, cfg, catalog, client, dict(os.environ))

    result = asyncio.run(run())
    (folder / FINISHED).write_text(datetime.now(UTC).isoformat() + "\n")
    typer.echo((results / "summary.md").read_text())
    typer.echo(
        f"promoted {result.winner}@{result.version}" if result.promoted else "nothing was promoted"
    )


def _items_for(cells: list[dict[str, Any]]) -> dict[tuple[str, str], Item]:
    """Rebuild the items a matrix answered, from their suites, which is possible because suites are seeded."""
    suites = load_suites()
    out: dict[tuple[str, str], Item] = {}
    for name in sorted({str(c["suite"]) for c in cells}):
        suite = suites.get(name)
        if suite is None:
            continue
        built = build(suite)
        if not isinstance(built, Skipped):
            out.update({(name, i.id): i for i in built})
    return out


@router_app.command("train")
def train_cmd(
    run: Path = typer.Argument(..., help="An eval run's output folder."),
    kinds: str = typer.Option(",".join(KINDS), "--kinds"),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Train predictors from an eval run's matrix and save each as its next version, without promoting it."""
    cfg, catalog = load_all(config)
    cells = load_cells(run)
    models = sorted({str(c["model"]) for c in cells})
    embedder = make_embedder(cfg.router.embedder.model, cfg.router.embedder.threads)
    ts = rt.build_training_set(cells, _items_for(cells), models, embedder)
    splits = rt.split(ts, seed=cfg.seed)
    prior = rt.prior_for(ts, splits["train"], catalog.entries)
    test = splits["test"]
    root = Path(cfg.router.artifacts_dir)
    for kind in _split(kinds):
        predictor = rt.fit(kind, ts, splits, prior)
        q, _ = router_eval.predict_matrix(predictor, [ts.features[i] for i in test], models)
        report = router_eval.evaluate(
            q, ts.labels[test], ts.costs[test], models, tasks=[ts.features[i].task for i in test]
        )
        version = rt.save_predictor(root, predictor, report.as_dict())
        typer.echo(router_eval.summary(f"{kind}@{version}", report))


@router_app.command("eval")
def eval_cmd(
    run: Path = typer.Argument(..., help="An eval run's output folder."),
    predictor: str = typer.Option(
        "live", "--predictor", help="A spec such as knn@v2, prior or live."
    ),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Score a predictor on every item of an eval run, with the metrics of design section 14.7."""
    cfg, catalog = load_all(config)
    cells = load_cells(run)
    models = sorted({str(c["model"]) for c in cells})
    embedder = make_embedder(cfg.router.embedder.model, cfg.router.embedder.threads)
    ts = rt.build_training_set(cells, _items_for(cells), models, embedder)
    chosen = load_predictor(
        Path(cfg.router.artifacts_dir), predictor, PriorPredictor(catalog.entries), embedder.name
    )
    q, _ = router_eval.predict_matrix(chosen, ts.features, models)
    report = router_eval.evaluate(q, ts.labels, ts.costs, models, tasks=ts.tasks)
    typer.echo(router_eval.summary(f"{chosen.name}@{chosen.version}", report))
    typer.echo(json.dumps(report.as_dict()["cost_to_reach"]))


@router_app.command("promoted")
def promoted_cmd(config: str | None = typer.Option(None, "--config")) -> None:
    """Show which router, task classifier and length model are live."""
    cfg, _ = load_all(config)
    typer.echo(
        json.dumps(artifacts.promoted(Path(cfg.router.artifacts_dir)), indent=2, sort_keys=True)
    )


@eval_app.command("synth")
def synth_cmd(
    family: str = typer.Option(..., "--family"),
    n: int = typer.Option(500, "--n"),
    seed: int = typer.Option(7, "--seed"),
    out: Path | None = typer.Option(None, "--out"),
) -> None:
    """Write one synthetic family as JSON Lines, the same items for the same family, count and seed."""
    if family not in FAMILIES:
        typer.echo(f"unknown family {family}; known: {', '.join(FAMILIES)}", err=True)
        raise typer.Exit(2)
    path = out or Path("results/synth") / f"{family}-{n}-{seed}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    count = write_family(family, n, seed, path)
    typer.echo(f"{count} items in {path}")
