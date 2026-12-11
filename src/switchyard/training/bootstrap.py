"""The router bootstrap, which trains the first live router without a human (design section 14.11).

It generates the synthetic families, checks their spread in a pilot, runs
the matrix through the gateway, trains every learned predictor, picks the
one with the best held-out APGR among those that pass the calibration gate,
gates it against the prior that routes today, and promotes it when it
passes. Free models answer every item, while paid models answer a sample
sized to the budget, then further rounds of the items the current router is
least sure about, until the budget is spent or held-out APGR stops
improving. Every label comes from a model's real answer and a program's
score, never from a guess.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import numpy.typing as npt

from switchyard.core.config import SwitchyardConfig
from switchyard.cost.catalog import Catalog
from switchyard.cost.estimate import estimate_api_cost_usd
from switchyard.evals import cascade_eval, router_eval
from switchyard.evals.cache import ResponseCache, cache_key
from switchyard.evals.reports import Group, planted_rates, summarize
from switchyard.evals.runner import (
    ModelInfo,
    Runner,
    RunSettings,
    model_info,
    prompt_tokens,
    request_body,
)
from switchyard.evals.spend import DEFAULT_PATH as SPEND_PATH
from switchyard.evals.suites import GENERATORS, Item, SampleSpec, Skipped, Suite, build
from switchyard.evals.synth.families import FAMILIES, TASK_OF, family_suite
from switchyard.execution.verifiers import LogprobCalibration
from switchyard.routing.embed import make_embedder
from switchyard.routing.engine import decision_cost, expected_output
from switchyard.routing.features import extract, routing_text
from switchyard.routing.predictors import artifacts
from switchyard.routing.predictors.base import QualityPredictor
from switchyard.routing.predictors.learned import KINDS, Learned
from switchyard.routing.predictors.prior import PriorPredictor
from switchyard.routing.tasks import TaskModel, read_seed
from switchyard.routing.tasks import train as train_tasks
from switchyard.training import router_train as rt
from switchyard.training.length_train import fit_lengths

SEED_TASKS = Path("datasets/tasks/seed.jsonl")


@dataclass
class BootstrapSettings:
    out_dir: Path
    artifacts_root: Path
    results_dir: Path
    families: list[str] = field(default_factory=lambda: list(FAMILIES))
    items_per_family: int = 500
    pilot_items: int = 50
    seed: int = 7
    max_usd: float = 25.0
    models: list[str] | None = None
    kinds: tuple[str, ...] = KINDS
    # Whether the parametric predictors also read the request's structure, which is its
    # tools, schema, tool results and messages, beside its text (M25).
    structure: bool = False
    lam: float = 40.0
    floor: float = 0.85
    # The calibration limit, judged on templates a predictor never saw, which is how every
    # report and the gate judge it. It is twice the design's 0.05 for seen templates,
    # because a held-out template can move a model's pass rate by half, which no
    # calibration fitted on other templates can foresee (ADR 0017).
    ece_max_unseen: float = 0.10
    min_labels: int = 200
    rounds: int = 3
    # Every family's templates are dealt into this many folds, and each fold is held out once.
    folds: int = 5
    # The families whose paid rounds may buy new answers, every one when None, while the
    # rest take only the answers already in the response cache.
    grow: list[str] | None = None
    doc_tokens: list[int] = field(default_factory=lambda: [4_000, 8_000, 16_000])
    promote: bool = True
    # The dev budget's ledger, which every paid round charges, so the budget
    # holds across bootstraps and eval runs alike.
    spend_path: Path = SPEND_PATH
    # The response cache, which outlives each run folder so that a later run pays nothing
    # for an answer already given (design section 14.11). None keeps it in the run folder.
    cache_path: Path | None = None


def _params(settings: BootstrapSettings) -> dict[str, Any]:
    """What each predictor is trained with beyond its defaults, which `knn` ignores."""
    return {"structure": True} if settings.structure else {}


@dataclass
class BootstrapResult:
    winner: str | None
    version: str | None
    promoted: bool
    reasons: list[str]
    reports: dict[str, router_eval.RouterReport]
    groups: list[Group]
    pilot: dict[str, dict[str, float]]
    spent_usd: float
    versions: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    split_overlap: int = 0
    gate: router_eval.Gate | None = None
    cascade: cascade_eval.CascadeReport | None = None
    ladder: dict[str, float] = field(default_factory=lambda: dict[str, float]())
    # Models that answered nothing usable, which keep their catalog priors.
    unlabelled: list[str] = field(default_factory=lambda: list[str]())


def _suite(settings: BootstrapSettings, family: str, n: int) -> Suite:
    extra = {"doc_tokens": settings.doc_tokens} if family == "synth_longctx" else {}
    return family_suite(family, n, settings.seed, **extra)


def _subset(family: str, tag: str, items: Sequence[Item]) -> Suite:
    """A suite of chosen items, registered under a name of its own for one round."""
    name = f"{family}@{tag}"
    chosen = list(items)
    GENERATORS[name] = lambda suite: chosen
    return Suite(
        name=family,
        source={"synthetic": name},
        license="written for this project",
        sample=SampleSpec(n=None),
        task=TASK_OF[family],
        scorer={"type": "per_item"},
        params={"temperature": 0, "max_output_tokens": 256},
    )


async def _run(
    settings: BootstrapSettings,
    config: SwitchyardConfig,
    catalog: Catalog,
    client: httpx.AsyncClient,
    env: Mapping[str, str],
    suites: dict[str, Suite],
    models: list[str],
    tag: str,
    max_usd: float | None,
) -> list[dict[str, Any]]:
    if not models or not suites:
        return []
    run = RunSettings(
        suites=sorted(suites),
        models=models,
        out_dir=settings.out_dir / tag,
        max_usd=max_usd,
        yes=True,
        cache_path=settings.cache_path or settings.out_dir / "responses.sqlite",
        spend_path=settings.spend_path,
        extra_suites=suites,
        concurrency=32,
        run_id=tag,
    )
    result = await Runner(run, config, catalog, client, env).run()
    return result.cells


def _models(config: SwitchyardConfig, settings: BootstrapSettings) -> tuple[list[str], list[str]]:
    """The free and the paid models to bootstrap, which are every enabled model unless named."""
    free: list[str] = []
    paid: list[str] = []
    for binding in config.models:
        provider = config.provider(binding.provider)
        if not binding.enabled or provider is None or binding.id in free + paid:
            continue
        if settings.models is not None and binding.id not in settings.models:
            continue
        (paid if provider.paid else free).append(binding.id)
    return free, paid


def labelled(models: Sequence[str], cells: Sequence[Mapping[str, Any]]) -> list[str]:
    """The models with at least one scored answer, because nothing can be learned about the rest,
    which keep their catalog priors, as a model the bootstrap never ran does (design section 14.11)."""
    scored = {
        str(c["model"])
        for c in cells
        if c.get("acceptable") is not None
        and not (isinstance(c["acceptable"], float) and c["acceptable"] != c["acceptable"])
    }
    return [m for m in models if m in scored]


def _spread(cells: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    rates: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for c in cells:
        if c.get("acceptable") is not None and not (
            isinstance(c["acceptable"], float) and c["acceptable"] != c["acceptable"]
        ):
            rates[str(c["suite"])][str(c["model"])].append(bool(c["acceptable"]))
    return {f: {m: sum(v) / len(v) for m, v in by.items() if v} for f, by in rates.items()}


async def bootstrap(
    settings: BootstrapSettings,
    config: SwitchyardConfig,
    catalog: Catalog,
    client: httpx.AsyncClient,
    env: Mapping[str, str],
) -> BootstrapResult:
    settings.out_dir.mkdir(parents=True, exist_ok=True)
    free, paid = _models(config, settings)
    models = free + paid
    suites = {f: _suite(settings, f, settings.items_per_family) for f in settings.families}
    items: dict[str, list[Item]] = {}
    for family, suite in suites.items():
        built = build(suite)
        if isinstance(built, Skipped):
            raise ValueError(built.reason)
        items[family] = built
    pilot_suites = {
        f: _subset(f, "pilot", items[f][: settings.pilot_items]) for f in settings.families
    }
    pilot_cells = await _run(
        settings, config, catalog, client, env, pilot_suites, free, "pilot", None
    )
    pilot = _spread(pilot_cells)
    cells = await _run(settings, config, catalog, client, env, suites, free, "free", None)
    spent = 0.0
    if paid:
        budget = settings.max_usd
        per_family = _first_round_size(settings, config, catalog, items, paid, budget)
        chosen = _first_round(settings, config, catalog, items, paid, budget)
        first = {f: _subset(f, "paid-1", chosen[f]) for f in settings.families}
        cells += await _run(settings, config, catalog, client, env, first, paid, "paid-1", budget)
        spent = sum(
            float(c.get("cost_usd") or 0.0)
            for c in cells
            if c["model"] in paid and not c.get("cached")
        )
        for round_ in range(2, settings.rounds + 1):
            left = budget - spent
            if left <= 0:
                break
            asked = {(str(c["suite"]), str(c["item_id"])) for c in cells if c["model"] in paid}
            growing = {
                f: v for f, v in items.items() if settings.grow is None or f in settings.grow
            }
            unsure = _least_sure(settings, catalog, models, cells, growing, asked, per_family)
            if not unsure:
                break
            suites_n = {f: _subset(f, f"paid-{round_}", chosen) for f, chosen in unsure.items()}
            cells += await _run(
                settings, config, catalog, client, env, suites_n, paid, f"paid-{round_}", left
            )
            spent = sum(
                float(c.get("cost_usd") or 0.0)
                for c in cells
                if c["model"] in paid and not c.get("cached")
            )
    trained_on = labelled(models, cells)
    if not trained_on:
        raise ValueError("no model answered any item, so there is nothing to train on")
    unlabelled = [m for m in models if m not in trained_on]
    models = trained_on
    by_key = {(f, i.id): i for f, chosen in items.items() for i in chosen}
    embedder = make_embedder(config.router.embedder.model, config.router.embedder.threads)
    ts = rt.build_training_set(cells, by_key, models, embedder)
    splits = rt.split(ts, seed=settings.seed)
    overlap = len(
        {ts.templates[i] for i in splits["train"]} & {ts.templates[i] for i in splits["test"]}
    )
    prior = rt.prior_for(ts, splits["train"], catalog.entries)
    # The predictors that would go live train on the split, while every report and the
    # gate read predictions for templates the predictor never saw, from template folds,
    # so each template is tested once rather than only the few the split held out.
    unseen, maps = _out_of_fold(settings, ts, catalog, models)
    trained: dict[str, Learned] = {
        kind: rt.recalibrate(rt.fit(kind, ts, splits, prior, params=_params(settings)), maps[kind])
        for kind in settings.kinds
    }
    every = np.arange(len(ts.keys))
    features = [ts.features[i] for i in every]
    tasks = [f.task for f in features]
    train_cost = estimated_costs(config, catalog, ts, every)
    reports: dict[str, router_eval.RouterReport] = {
        kind: router_eval.evaluate(q, ts.labels, ts.costs, models, est_cost=train_cost, tasks=tasks)
        for kind, (q, _) in unseen.items()
    }

    # The prior trained on these labels is a candidate too, as design section 14.11 says.
    candidates = ["prior", *settings.kinds]
    trained_any: dict[str, QualityPredictor] = {"prior": prior, **trained}
    limit, least = settings.ece_max_unseen, settings.min_labels
    passing = [k for k in candidates if calibrated(reports[k], models, limit, least)]
    reasons: list[str] = []
    winner = max(passing, key=lambda k: reports[k].apgr.estimate) if passing else None
    if winner is None:
        reasons.append("no learned predictor passed the calibration gate")
    versions = {
        kind: rt.save_predictor(settings.artifacts_root, trained[kind], reports[kind].as_dict())
        for kind in settings.kinds
    }
    versions["prior"] = rt.save_prior(
        settings.artifacts_root, prior, reports["prior"].as_dict(), ts.embedder
    )
    promoted = False
    gate_result: router_eval.Gate | None = None
    if winner is not None:
        live = PriorPredictor(catalog.entries)
        candidate = unseen[winner]
        current = router_eval.predict_matrix(live, features, models)
        verdict = router_eval.gate(
            candidate,
            current,
            ts.labels,
            ts.costs,
            train_cost,
            reports[winner],
            lam=settings.lam,
            floor=settings.floor,
            ece_max=settings.ece_max_unseen,
            min_labels=settings.min_labels,
        )
        reasons += verdict.reasons
        gate_result = verdict
        if verdict.passed and settings.promote:
            artifacts.promote(
                settings.artifacts_root, winner, versions[winner], reason="bootstrap gate passed"
            )
            artifacts.promote_router(settings.artifacts_root, winner, versions[winner])
            promoted = True
    if winner is not None:
        val = splits["val"]
        q_val, _ = router_eval.predict_matrix(
            trained_any[winner], [ts.features[i] for i in val], models
        )
        ladder = router_eval.tune_ladder(
            q_val,
            ts.labels[val],
            ts.costs[val],
            estimated_costs(config, catalog, ts, val),
            models,
            lam=settings.lam,
            floor=settings.floor,
        )
    else:
        ladder = {}
    task_version = _train_tasks(settings, ts, splits, embedder)
    if promoted:
        artifacts.promote(
            settings.artifacts_root,
            "tasks",
            task_version,
            reason="trained with the bootstrap router",
        )
    cascade_report, calibration = _cascade(ts, splits, cells, models, catalog)
    if calibration is not None:
        verifier_version = artifacts.next_version(settings.artifacts_root, "verifiers")
        folder = settings.artifacts_root / "verifiers" / verifier_version
        params = {"threshold": cascade_report.threshold} if cascade_report else {}
        artifacts.save(
            folder,
            artifacts.Manifest(
                "verifiers", verifier_version, "logprob", list(models), ts.embedder, "", "", params
            ),
            {"empty": np.zeros(0)},
        )
        (folder / "logprob.json").write_text(calibration.to_json() + "\n")
        if promoted:
            artifacts.promote(
                settings.artifacts_root,
                "verifiers",
                verifier_version,
                reason="fitted with the bootstrap router",
            )
    lengths, length_metrics = fit_lengths(cells, test_keys={ts.keys[i] for i in splits["test"]})
    length_version = artifacts.next_version(settings.artifacts_root, "length")
    lengths.save(settings.artifacts_root / "length" / length_version, length_metrics)
    if promoted:
        artifacts.promote(
            settings.artifacts_root,
            "length",
            length_version,
            reason="trained with the bootstrap router",
        )
    groups = summarize(cells, planted_rates(config))
    result = BootstrapResult(
        winner=winner,
        version=versions.get(winner) if winner else None,
        promoted=promoted,
        reasons=reasons,
        reports=reports,
        groups=groups,
        pilot=pilot,
        spent_usd=spent,
        versions={**versions, "tasks": task_version, "length": length_version},
        split_overlap=overlap,
        gate=gate_result,
        ladder=ladder,
        cascade=cascade_report,
        unlabelled=unlabelled,
    )
    write_results(settings.results_dir, result)
    return result


def calibrated(
    report: router_eval.RouterReport, models: Sequence[str], limit: float, min_labels: int
) -> bool:
    """Whether every model with enough labels has a calibration error within the limit."""
    return all(report.ece[m] <= limit for m in models if report.labels[m] >= min_labels)


def _out_of_fold(
    settings: BootstrapSettings, ts: rt.TrainingSet, catalog: Catalog, models: list[str]
) -> tuple[dict[str, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]], dict[str, Any]]:
    """Each candidate's predictions for every item from a copy trained without its template,
    and for each learned kind the isotonic maps fitted on all of those predictions.

    A copy's own maps come from a few validation templates and do not carry over to
    templates it never saw, so each fold's predictions are calibrated with maps fitted
    on the other folds' scores, which keeps the calibration itself out of sample, and
    the predictor that would go live takes the maps fitted on every fold's scores.
    """
    n = len(ts.keys)
    kinds = ["prior", *settings.kinds]
    out = {k: (np.zeros((n, len(models))), np.zeros((n, len(models)))) for k in kinds}
    scores = {k: np.full((n, len(models)), np.nan) for k in settings.kinds}
    copies: list[tuple[npt.NDArray[np.int64], QualityPredictor, dict[str, Learned]]] = []
    for fold in rt.template_folds(ts, seed=settings.seed, folds=settings.folds):
        held = fold["test"]
        if not len(held):
            continue
        prior = rt.prior_for(ts, fold["train"], catalog.entries)
        fitted = {
            kind: rt.fit(kind, ts, fold, prior, params=_params(settings)) for kind in settings.kinds
        }
        for kind, predictor in fitted.items():
            scores[kind][held] = rt.raw_scores(predictor, ts, held)
        copies.append((held, prior, fitted))
    for held, prior, fitted in copies:
        others = np.ones(n, dtype=bool)
        others[held] = False
        features = [ts.features[i] for i in held]
        q, s = router_eval.predict_matrix(prior, features, models)
        out["prior"][0][held], out["prior"][1][held] = q, s
        for kind, predictor in fitted.items():
            maps = rt.calibration_from(scores[kind][others], ts.labels[others])
            q, s = router_eval.predict_matrix(rt.recalibrate(predictor, maps), features, models)
            out[kind][0][held], out[kind][1][held] = q, s
    live = {kind: rt.calibration_from(scores[kind], ts.labels) for kind in settings.kinds}
    return out, live


def estimated_costs(
    config: SwitchyardConfig,
    catalog: Catalog,
    ts: rt.TrainingSet,
    rows: Sequence[int] | npt.NDArray[np.int64],
) -> npt.NDArray[np.float64]:
    """Decision costs per item and model, worked out the way the gateway estimates a request's."""
    out = np.zeros((len(rows), len(ts.models)))
    for m, model in enumerate(ts.models):
        info = model_info(config, catalog, model)
        provider = config.provider(info.provider_id)
        local = provider is not None and provider.local
        if info.entry is None:
            continue
        for j, i in enumerate(rows):
            f = ts.features[i]
            tokens = max(f.input_tokens.values())
            out[j, m] = decision_cost(
                info.entry, local, tokens, expected_output(info.entry, f.task, None)
            )
    return out


def _cascade(
    ts: rt.TrainingSet,
    splits: Mapping[str, Any],
    cells: Sequence[Mapping[str, Any]],
    models: list[str],
    catalog: Catalog,
) -> tuple[cascade_eval.CascadeReport | None, LogprobCalibration | None]:
    """Fit the logprob verifier on the training items and measure a two-step cascade on the test items."""
    if len(models) < 2:
        return None, None
    train_rows = set(splits["train"].tolist())
    mean_cost = np.nanmean(ts.costs[splits["train"]], axis=0)
    mean_q = np.nanmean(ts.labels[splits["train"]], axis=0)
    weak, strong = models[int(np.argmin(mean_cost))], models[int(np.argmax(mean_q))]
    entry = catalog.get(weak)
    if weak == strong or entry is None or not entry.capabilities.logprobs:
        return None, None
    rows = cascade_eval.rows_from(cells, weak, strong)
    train_keys = {ts.keys[i] for i in train_rows}
    test_keys = {ts.keys[i] for i in splits["test"].tolist()}
    fit_rows = [r for r in rows if r.item in train_keys]
    held = [r for r in rows if r.item in test_keys]
    calibration = cascade_eval.fit_calibration(fit_rows, weak)
    if not calibration.maps or not held:
        return None, None
    threshold = cascade_eval.tune(fit_rows, cascade_eval.scores(fit_rows, weak, calibration))
    report = cascade_eval.evaluate(held, cascade_eval.scores(held, weak, calibration), threshold)
    return report, calibration


def _least_sure(
    settings: BootstrapSettings,
    catalog: Catalog,
    models: list[str],
    cells: Sequence[Mapping[str, Any]],
    items: Mapping[str, list[Item]],
    asked: set[tuple[str, str]],
    per_family: int,
) -> dict[str, list[Item]]:
    """The unasked items whose predicted acceptance for some model is closest to one half."""
    by_key = {(f, i.id): i for f, chosen in items.items() for i in chosen}
    embedder = make_embedder("hash")
    ts = rt.build_training_set(cells, by_key, models, embedder)
    if len(ts.keys) < 20:
        return {}
    rows = np.arange(len(ts.keys))
    splits = {"train": rows, "val": rows[: min(len(rows), 50)], "test": rows[:0]}
    knn = rt.fit("knn", ts, splits, rt.prior_for(ts, rows, catalog.entries))
    out: dict[str, list[Item]] = {}
    for family, chosen in items.items():
        pool = [i for i in chosen if (family, i.id) not in asked]
        scored: list[tuple[float, Item]] = []
        for item in pool:
            req = rt.request_for(item)
            emb = embedder.embed([routing_text(req)])[0]
            feats = extract(
                req,
                input_tokens={"*": rt.COUNTER.count_request(req)},
                sensitivity="internal",
                emb=emb,
            )
            q = knn.predict(feats, models)
            scored.append((min(abs(q[m].mean - 0.5) for m in models), item))
        scored.sort(key=lambda pair: pair[0])
        if scored:
            out[family] = [item for _, item in scored[:per_family]]
    return out


def _cached(
    cache: ResponseCache, model: str, upstream: str, body: dict[str, Any]
) -> dict[str, Any] | None:
    return cache.get(cache_key(model, upstream, body, 0))


def _first_round(
    settings: BootstrapSettings,
    config: SwitchyardConfig,
    catalog: Catalog,
    items: Mapping[str, list[Item]],
    paid: list[str],
    budget: float,
) -> dict[str, list[Item]]:
    """Each family's first paid items, which every paid model answers, bought with an equal share.

    An answer already in the response cache costs nothing, so an item every paid
    model answered before is always asked again, which is how a later bootstrap
    grows the set that every model has answered. Half the budget is then split
    evenly among the families that may grow, which is every family unless
    `grow` names some, so a cheap family asks many more items than a dear one,
    where one size for every family let the dearest set it. Each new answer goes
    to the template with the fewest items so far, because templates are what the
    gate holds out, so a template added later is filled before an old one gets
    more. An unasked item is priced with the output length the model actually
    wrote for its family, read from the cached answers, because the catalog's
    default length put an earlier first round at 2.6 times what it cost.
    """
    growing = [f for f in items if settings.grow is None or f in settings.grow]
    share = budget * 0.5 / max(1, len(growing))
    cache = ResponseCache(settings.cache_path or settings.out_dir / "responses.sqlite")
    infos = {m: model_info(config, catalog, m) for m in paid}
    out: dict[str, list[Item]] = {}
    try:
        for family, chosen in items.items():
            suite = _subset(family, "paid-1", [])
            written: dict[str, list[int]] = defaultdict(list)
            missing: dict[str, list[tuple[str, dict[str, Any]]]] = {}
            for item in chosen:
                missing[item.id] = []
                for model, info in infos.items():
                    if item.tools and info.entry and info.entry.capabilities.tools == "none":
                        continue  # a model that takes no tools cannot answer, so it is not missing
                    body = request_body(suite, item, model, 0)
                    hit = _cached(cache, model, info.upstream, body)
                    if hit is not None:
                        written[model].append(int(hit.get("output_tokens") or 0))
                    elif info.entry is not None:
                        missing[item.id].append((model, body))
            free = [item for item in chosen if not missing[item.id]]
            picked = list(free)
            if family in growing:
                cost = {item.id: _price(infos, written, missing[item.id], item) for item in chosen}
                unasked = [item for item in chosen if missing[item.id]]
                picked += _least_covered(unasked, free, cost, share)
            place = {item.id: n for n, item in enumerate(chosen)}
            limit = max(len(free), settings.items_per_family)
            out[family] = sorted(picked, key=lambda item: place[item.id])[:limit]
    finally:
        cache.close()
    return out


def _price(
    infos: Mapping[str, ModelInfo],
    written: Mapping[str, list[int]],
    missing: Sequence[tuple[str, dict[str, Any]]],
    item: Item,
) -> float:
    """What the models that never answered an item would charge for it, at the lengths they write."""
    total = 0.0
    for model, body in missing:
        entry = infos[model].entry
        assert entry is not None
        lengths = written.get(model) or []
        expected = (
            round(sum(lengths) / len(lengths))
            if lengths
            else entry.output_tokens_for(item.task or "other")
        )
        total += estimate_api_cost_usd(
            entry,
            input_tokens=prompt_tokens(body),
            expected_cached=0,
            planned_writes={},
            expected_output=expected,
        )
    return total


def _least_covered(
    unasked: Sequence[Item], free: Sequence[Item], cost: Mapping[str, float], share: float
) -> list[Item]:
    """The unasked items to buy, each going to the template with the fewest items so far."""
    covered: dict[str, int] = defaultdict(int)
    for item in free:
        covered[str(item.meta.get("template", ""))] += 1
    queues: dict[str, list[Item]] = defaultdict(list)
    for item in unasked:
        queues[str(item.meta.get("template", ""))].append(item)
    bought: list[Item] = []
    spent = 0.0
    while queues:
        template = min(queues, key=lambda t: (covered[t], t))
        item = queues[template].pop(0)
        if spent + cost[item.id] > share:
            del queues[template]
            continue
        spent += cost[item.id]
        bought.append(item)
        covered[template] += 1
        if not queues[template]:
            del queues[template]
    return bought


def _first_round_size(
    settings: BootstrapSettings,
    config: SwitchyardConfig,
    catalog: Catalog,
    items: Mapping[str, list[Item]],
    paid: list[str],
    budget: float,
) -> int:
    """Items per family for each round of uncertainty sampling, which the first round's estimate sizes."""
    per_item = 0.0
    for model in paid:
        info = model_info(config, catalog, model)
        if info.entry is None:
            continue
        for family, chosen in items.items():
            for item in chosen[:20]:
                body = request_body(_suite(settings, family, 1), item, model, 0)
                per_item += estimate_api_cost_usd(
                    info.entry,
                    input_tokens=prompt_tokens(body),
                    expected_cached=0,
                    planned_writes={},
                    expected_output=info.entry.output_tokens_for(item.task or "other"),
                ) / min(20, len(chosen))
    per_item /= max(1, len(items))
    affordable = (
        math.floor(budget * 0.5 / per_item / max(1, len(items)))
        if per_item > 0
        else settings.items_per_family
    )
    return max(1, min(settings.items_per_family, affordable))


def _train_tasks(
    settings: BootstrapSettings, ts: rt.TrainingSet, splits: Mapping[str, Any], embedder: Any
) -> str:
    """Retrain the task classifier on the seed prompts and the training items' routing texts."""
    texts, tasks = read_seed(SEED_TASKS) if SEED_TASKS.exists() else ([], [])
    for i in splits["train"]:
        texts.append(routing_text(rt.request_for(ts.items[i])))
        tasks.append(ts.features[i].task)
    version = artifacts.next_version(settings.artifacts_root, "tasks")
    model: TaskModel = train_tasks(texts, tasks, embedder, version=version)
    model.save(settings.artifacts_root / "tasks" / version)
    return version


def write_results(folder: Path, result: BootstrapResult) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    data = {
        "winner": result.winner,
        "version": result.version,
        "promoted": result.promoted,
        "reasons": result.reasons,
        "spent_usd": result.spent_usd,
        "versions": result.versions,
        "split_template_overlap": result.split_overlap,
        "ladder_thresholds": result.ladder,
        "cascade": None
        if result.cascade is None
        else {
            "threshold": result.cascade.threshold,
            "escalation_rate": result.cascade.escalation_rate,
            "quality_vs_strong": list(vars(result.cascade.quality_vs_strong).values()),
            "cost_vs_strong": list(vars(result.cascade.cost_vs_strong).values()),
        },
        "gate": None
        if result.gate is None
        else {
            "passed": result.gate.passed,
            "reasons": result.gate.reasons,
            "matched_lambda": result.gate.matched_lambda,
            "savings_at_app_lambda": list(vars(result.gate.savings_at_app_lambda).values()),
            "quality_change_at_app_lambda": list(
                vars(result.gate.quality_change_at_app_lambda).values()
            ),
        },
        "pilot": result.pilot,
        "unlabelled": result.unlabelled,
        "reports": {k: r.as_dict() for k, r in result.reports.items()},
        "skills": [
            {
                "model": g.model,
                "task": g.task,
                "n": g.n,
                "accepted": g.accepted,
                "planted": g.planted,
                "contains": g.contains_planted,
            }
            for g in result.groups
        ],
    }
    (folder / "metrics.json").write_text(
        json.dumps(data, indent=2, sort_keys=True, default=str) + "\n"
    )
    lines = ["# Router bootstrap", ""]
    lines.append(
        f"The winner is {result.winner or 'none'}"
        + (f" at {result.version}" if result.version else "")
        + (", which was promoted." if result.promoted else ", which was not promoted.")
    )
    for reason in result.reasons:
        lines.append(f"It was held back because {reason}.")
    if result.unlabelled:
        lines.append(
            f"{', '.join(result.unlabelled)} answered no item, so the router keeps their catalog priors."
        )
    lines.append(
        f"Paid spend was ${result.spent_usd:.4f}, and {result.split_overlap} templates appear in both the training and the test split."
    )
    if result.gate is not None and not math.isnan(result.gate.savings_at_app_lambda.estimate):
        g = result.gate
        matched = "no setting" if g.matched_lambda is None else f"lambda {g.matched_lambda:.3g}"
        lines.append(
            f"It matches live quality at no higher cost with {matched}. At the app's own lambda it would "
            f"save ${g.savings_at_app_lambda.estimate:.6f} a request "
            f"[{g.savings_at_app_lambda.low:.6f}, {g.savings_at_app_lambda.high:.6f}] with a quality change of "
            f"{g.quality_change_at_app_lambda.estimate:+.3f} "
            f"[{g.quality_change_at_app_lambda.low:+.3f}, {g.quality_change_at_app_lambda.high:+.3f}]."
        )
    if result.cascade is not None:
        c = result.cascade
        lines.append(
            f"A two-step cascade with the logprob verifier at threshold {c.threshold:.2f} escalates "
            f"{c.escalation_rate:.1%} of held-out items and costs {c.cost_vs_strong.estimate:+.6f} USD a request "
            f"against always using the strong model, with a quality change of {c.quality_vs_strong.estimate:+.3f} "
            f"[{c.quality_vs_strong.low:+.3f}, {c.quality_vs_strong.high:+.3f}]."
        )
    lines += [
        "",
        "| predictor | APGR (95% interval) | task ceiling | CPT 80% | ECE by model |",
        "|---|---|---|---|---|",
    ]
    for name, r in result.reports.items():
        ceiling = f"{r.ceiling:.3f}" if r.ceiling is not None else ""
        eces = ", ".join(f"{m} {v:.3f}" for m, v in r.ece.items())
        lines.append(
            f"| {name} | {r.apgr.estimate:.3f} [{r.apgr.low:.3f}, {r.apgr.high:.3f}] | {ceiling} | {r.cpt.get('80%')} | {eces} |"
        )
    lines += ["", "| model | task | acceptable | planted | contains |", "|---|---|---|---|---|"]
    for g in result.groups:
        planted = f"{g.planted:.3f}" if g.planted is not None else ""
        contains = "" if g.contains_planted is None else ("yes" if g.contains_planted else "no")
        lines.append(f"| {g.model} | {g.task} | {g.accepted}/{g.n} | {planted} | {contains} |")
    (folder / "summary.md").write_text("\n".join(lines) + "\n")
