"""The router bootstrap's first paid round, which every paid model answers (design section 14.11)."""

from __future__ import annotations

from pathlib import Path

from support.gateway import fake_config
from switchyard.cost.catalog import load_catalog
from switchyard.evals.cache import ResponseCache, cache_key
from switchyard.evals.runner import model_info, request_body
from switchyard.evals.suites import build
from switchyard.training.bootstrap import BootstrapSettings, _first_round, _subset, _suite

PAID = {"providers": [{"id": "fake-api", "kind": "fake", "simulate_paid": True}]}


def plan(tmp_path: Path, budget: float, answered: int, length: int = 1) -> dict[str, int]:
    """Items per family for a budget, after `answered` classify items were answered before."""
    config = fake_config(tmp_path, overrides=PAID)
    catalog = load_catalog(config.catalog)
    settings = BootstrapSettings(
        out_dir=tmp_path,
        artifacts_root=tmp_path / "artifacts",
        results_dir=tmp_path / "results",
        items_per_family=40,
        cache_path=tmp_path / f"cache-{answered}-{length}.sqlite",
        families=["synth_classify", "synth_longctx"],
    )
    items = {f: build(_suite(settings, f, 40)) for f in settings.families}
    assert settings.cache_path is not None
    cache = ResponseCache(settings.cache_path)
    upstream = model_info(config, catalog, "fake/large").upstream
    for item in items["synth_classify"][:answered]:
        body = request_body(_subset("synth_classify", "paid-1", []), item, "fake/large", 0)
        cache.put(
            cache_key("fake/large", upstream, body, 0), "fake/large", {"output_tokens": length}
        )
    cache.close()
    chosen = _first_round(settings, config, catalog, items, ["fake/large"], budget)
    return {f: len(v) for f, v in chosen.items()}


def test_items_answered_before_are_asked_again_for_free(tmp_path: Path) -> None:
    # A budget too small for any new answer still asks again what every model answered.
    assert plan(tmp_path, 1e-9, answered=3) == {"synth_classify": 3, "synth_longctx": 0}


def test_a_cheap_family_asks_more_items_than_a_dear_one_for_the_same_share(
    tmp_path: Path,
) -> None:
    sizes = plan(tmp_path, 0.02, answered=0)
    assert sizes["synth_classify"] > sizes["synth_longctx"] >= 0


def test_unasked_items_are_priced_with_the_lengths_the_model_wrote(tmp_path: Path) -> None:
    # Short cached answers make the next items cheaper than the catalog's 200 tokens would.
    short = plan(tmp_path, 0.01, answered=2, length=1)
    long = plan(tmp_path, 0.01, answered=2, length=2000)
    assert short["synth_classify"] > long["synth_classify"] >= 2
