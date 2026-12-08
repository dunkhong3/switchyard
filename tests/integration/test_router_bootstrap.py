"""The router bootstrap on the fake models, which holds the acceptance checks of M7 (Gate 2)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from support.gateway import gateway_harness
from switchyard.cli.eval_cmds import in_process, smoke_config
from switchyard.cost.catalog import load_catalog
from switchyard.evals.suites import build
from switchyard.evals.synth.families import family_suite
from switchyard.routing.embed import HashEmbedder
from switchyard.routing.features import extract, routing_text
from switchyard.routing.predictors import artifacts
from switchyard.routing.predictors.learned import load_predictor
from switchyard.routing.predictors.prior import PriorPredictor
from switchyard.training import router_train as rt
from switchyard.training.bootstrap import BootstrapSettings, bootstrap


@pytest.fixture(scope="module")
def booted(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    import asyncio

    root = tmp_path_factory.mktemp("boot")
    config = smoke_config(root / "cfg")
    catalog = load_catalog(config.catalog)
    settings = BootstrapSettings(
        out_dir=root / "run",
        artifacts_root=root / "artifacts",
        results_dir=root / "results",
        items_per_family=800,
        spend_path=root / "spend.json",
    )

    async def run() -> Any:
        async with in_process(config, catalog, {}) as client:
            return await bootstrap(settings, config, catalog, client, {})

    return {"result": asyncio.run(run()), "root": root, "catalog": catalog}


def test_the_bootstrap_recovers_the_planted_skill_table(booted: dict[str, Any]) -> None:
    groups = booted["result"].groups
    assert len(groups) == 14
    assert all(g.contains_planted for g in groups), [
        (g.model, g.task, g.accepted) for g in groups if not g.contains_planted
    ]


def test_every_item_is_judged_by_a_predictor_that_never_saw_its_template(
    booted: dict[str, Any],
) -> None:
    # Regression: the reports and the gate read only the templates that the split held out,
    # which on real models were templates every model handled, so the gate never had enough
    # items that separate the models.
    result = booted["result"]
    answered: Counter[str] = Counter()
    for group in result.groups:
        answered[group.model] += group.n
    for report in result.reports.values():
        assert report.labels == {model: answered[model] for model in report.labels}


def test_no_template_is_in_both_training_and_test(booted: dict[str, Any]) -> None:
    assert booted["result"].split_overlap == 0


def test_the_winner_is_calibrated_and_promoted(booted: dict[str, Any]) -> None:
    result = booted["result"]
    assert result.promoted, result.reasons
    report = result.reports[result.winner]
    assert all(value <= 0.05 for value in report.ece.values()), report.ece
    entry = artifacts.promoted(booted["root"] / "artifacts")["router"]
    assert (entry["name"], entry["version"]) == (result.winner, result.version)
    assert (booted["root"] / "results" / "summary.md").exists()


def test_learned_routers_reach_what_the_fakes_allow(booted: dict[str, Any]) -> None:
    """APGR against the ceiling the fakes allow, which ADR 0017 explains is below 0.8."""
    for kind, report in booted["result"].reports.items():
        assert report.ceiling is not None
        assert report.apgr.estimate >= 0.9 * report.ceiling, (kind, report.apgr, report.ceiling)
        assert report.apgr.low > 0.5, kind


def test_the_promoted_router_sends_extract_to_small_and_reason_to_large(
    booted: dict[str, Any],
) -> None:
    root = booted["root"] / "artifacts"
    prior = PriorPredictor(booted["catalog"].entries)
    live = load_predictor(root, "live", prior, HashEmbedder().name)
    assert live is not prior
    embedder = HashEmbedder()
    for family, small_wins in (("synth_extract", True), ("synth_reason", False)):
        items = build(family_suite(family, 30, seed=99))
        assert not isinstance(items, type(None))
        picks = []
        for item in items:  # type: ignore[union-attr]
            req = rt.request_for(item)
            emb = embedder.embed([routing_text(req)])[0]
            feats = extract(req, input_tokens={"*": 200}, sensitivity="internal", emb=emb)
            feats = type(feats)(**{**feats.__dict__, "task": item.task})
            q = live.predict(feats, ["fake/small", "fake/large"])
            picks.append(q["fake/small"].lcb() >= 0.85)
        share = sum(picks) / len(picks)
        assert (share > 0.9) if small_wins else (share < 0.1), (family, share)


async def test_the_gateway_routes_with_the_promoted_router(
    booted: dict[str, Any], tmp_path: Path
) -> None:
    overrides = {
        "router": {
            "embedder": {"model": "hash"},
            "artifacts_dir": str(booted["root"] / "artifacts"),
        }
    }
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        extract_body = {
            "model": "switchyard/economy",
            "messages": [
                {
                    "role": "user",
                    "content": "Extract the person, the firm, the place and the amount in millions of dollars as JSON.\\n\\nAna Ruiz of Cobalt Labs told reporters in Porto that revenue reached 41.5 million dollars.",
                }
            ],
        }
        resp = await h.client.post("/v1/chat/completions", json=extract_body)
        assert resp.status_code == 200, resp.text
        result = booted["result"]
        assert resp.headers["x-switchyard-router"] == f"{result.winner}@{result.version}"
        assert resp.headers["x-switchyard-model"] == "fake/small"
        reason_body = {
            "model": "switchyard/economy",
            "messages": [
                {
                    "role": "user",
                    "content": "Solve step by step: a team works 4 shifts of 9 hours for 3 weeks. How many hours? End with 'Answer: <number>'.",
                }
            ],
        }
        resp = await h.client.post("/v1/chat/completions", json=reason_body)
        assert resp.headers["x-switchyard-model"] == "fake/large"


def test_offline_the_cascade_costs_less_than_always_large_within_a_point(
    booted: dict[str, Any],
) -> None:
    """The offline acceptance check of M8, on the bootstrap's held-out items."""
    cascade = booted["result"].cascade
    assert cascade is not None
    assert cascade.cost_vs_strong.high < 0
    assert cascade.quality_vs_strong.low >= -0.01
    assert artifacts.resolve(booted["root"] / "artifacts", "verifiers@live") is not None
