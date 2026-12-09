"""The router bootstrap's first paid round, which every paid model answers (design section 14.11)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from support.gateway import fake_config
from switchyard.cost.catalog import load_catalog
from switchyard.evals.cache import ResponseCache, cache_key
from switchyard.evals.runner import model_info, request_body
from switchyard.evals.suites import build
from switchyard.training.bootstrap import BootstrapSettings, _first_round, _subset, _suite

PAID = {"providers": [{"id": "fake-api", "kind": "fake", "simulate_paid": True}]}


def plan(
    tmp_path: Path,
    budget: float,
    answered: int,
    length: int = 1,
    grow: list[str] | None = None,
    chosen_out: dict[str, list[str]] | None = None,
) -> dict[str, int]:
    """Items per family for a budget, after `answered` classify items were answered before."""
    config = fake_config(tmp_path, overrides=PAID)
    catalog = load_catalog(config.catalog)
    settings = BootstrapSettings(
        out_dir=tmp_path,
        artifacts_root=tmp_path / "artifacts",
        results_dir=tmp_path / "results",
        items_per_family=40,
        cache_path=tmp_path / f"cache-{answered}-{length}-{grow}.sqlite",
        families=["synth_classify", "synth_longctx"],
        grow=grow,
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
    if chosen_out is not None:
        chosen_out.update({f: [str(i.meta["template"]) for i in v] for f, v in chosen.items()})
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


def test_each_new_answer_goes_to_the_template_with_the_fewest_items(tmp_path: Path) -> None:
    # The first 12 classify items were answered before, unevenly across templates, and the
    # budget buys the next items for whichever templates have fewest at the time.
    before: dict[str, list[str]] = {}
    after: dict[str, list[str]] = {}
    plan(tmp_path / "before", 1e-9, answered=12, chosen_out=before)
    plan(tmp_path / "after", 0.004, answered=12, chosen_out=after)
    had, has = Counter(before["synth_classify"]), Counter(after["synth_classify"])
    most = max(had, key=lambda t: had[t])
    assert sum(has.values()) > sum(had.values())
    assert min(has.values()) > min(had.values())
    # The best-covered template gains nothing while another still has fewer items than it had.
    assert has[most] == had[most] or min(has.values()) >= had[most]


def test_a_family_that_may_not_grow_reuses_only_cached_answers(tmp_path: Path) -> None:
    sizes = plan(tmp_path, 1.0, answered=3, grow=["synth_longctx"])
    assert sizes["synth_classify"] == 3
    assert sizes["synth_longctx"] > 0
