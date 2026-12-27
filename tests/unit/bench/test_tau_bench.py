"""The split of tau-bench, what a split by domain comes to, and the report (M36, ADR 0051)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from switchyard.bench.publish import readme_block, tau_block
from switchyard.bench.tau_bench import (
    DOMAINS,
    FROZEN,
    HALF,
    ROUTED,
    SINGLES,
    arm_figures,
    best_split,
    by_split,
    halves,
)

LUNA, HAIKU, TERRA = SINGLES
PILOT = {
    "airline": [4, 43, 22, 14, 17],
    "retail": [23, 7, 39, 20, 43],
    "telecom": [5, 11, 10, 25, 36],
}
# What a conversation costs on each model, in dollars.
COST = {LUNA: 0.004, HAIKU: 0.006, TERRA: 0.05}


def rows(model: str, solved: dict[str, int], n: int = 25) -> list[dict[str, Any]]:
    """An arm's conversations, of which the first few of each domain are solved."""
    return [
        {
            "task": f"{domain}-{i:02d}",
            "domain": domain,
            "passed": i < solved[domain],
            "ended": "user_stop",
            "attempts": 1,
            "steps": 10,
            "models": {model: 10},
            "input_tokens": 1000,
            "cached_input_tokens": 500,
            "output_tokens": 100,
            "cut": 0,
            "seconds": 20.0,
            "cost_usd": COST[model],
            "customer_usd": 0.002,
            "judge_usd": 0.0,
        }
        for domain in DOMAINS
        for i in range(n)
    ]


def solved(airline: int, retail: int, telecom: int) -> dict[str, int]:
    return dict(zip(DOMAINS, (airline, retail, telecom), strict=True))


ALONE = {
    LUNA: rows(LUNA, solved(10, 19, 8)),
    HAIKU: rows(HAIKU, solved(18, 15, 9)),
    TERRA: rows(TERRA, solved(19, 20, 21)),
}


def test_the_split_is_the_one_that_was_written_down_before_the_first_call() -> None:
    # The first five of each half are the pilot, so a new order would change what it played.
    assert {d: halves(d)[0][:5] for d in DOMAINS} == PILOT
    for domain in DOMAINS:
        learn, test = halves(domain)
        assert len(learn) == len(test) == HALF
        assert sorted([*learn, *test]) == list(range(FROZEN))
    assert halves("airline") != halves("retail")


def test_the_best_split_is_the_cheapest_that_solves_nearly_what_the_best_model_does() -> None:
    # Terra solves 60, so a split has to solve 57. Haiku is one short in airline and Luna one
    # short in retail, and neither is any use in telecom.
    found = best_split(ALONE, SINGLES, 3)
    assert found["models"] == {"airline": HAIKU, "retail": LUNA, "telecom": TERRA}
    assert found["passed"] == 18 + 19 + 21
    assert found["cost_usd"] == pytest.approx(25 * (COST[HAIKU] + COST[LUNA] + COST[TERRA]))
    assert best_split(ALONE, SINGLES, fewer=0)["passed"] >= 60
    assert by_split(ALONE, dict.fromkeys(DOMAINS, TERRA))["passed"] == 60


def summary(part: str, serves: dict[str, str]) -> dict[str, Any]:
    """A run whose router served each domain with the model that `serves` gives it."""
    arms = [{**arm_figures(m, ALONE[m]), "alone": m} for m in SINGLES]
    metrics: dict[str, Any] = {
        "part": part,
        "tasks": 75,
        "customer": LUNA,
        "rule": {"beside": TERRA, "margin": 0.06, "fewer": 3, "saving": 0.25},
        "one_model": len(set(serves.values())) == 1,
        "choices": [
            {
                "domain": d,
                "serves": serves[d],
                "default_serves": TERRA,
                "estimates": [{"model": LUNA, "q": 0.5}, {"model": TERRA, "q": 0.8}],
            }
            for d in DOMAINS
        ],
        "arms": arms,
    }
    if part == "test":
        played = [r for d in DOMAINS for r in ALONE[serves[d]] if r["domain"] == d]
        metrics["arms"] = [*arms, {**arm_figures(ROUTED, played), "models": list(SINGLES)}]
        routed = {"arm": ROUTED, "passed": 58, "saved": 0.6, "won": True}
        metrics["verdict"] = {"arm": TERRA, "model": TERRA, "fewer": 3, "saving": 0.25}
        metrics["verdict"]["routed"] = [routed]
        metrics["default_floor"] = by_split(ALONE, dict.fromkeys(DOMAINS, TERRA))
        metrics["best_split"] = best_split(ALONE, SINGLES, 3)
    return {
        "experiment": "tau-bench",
        "run_id": "r",
        "git_sha": "0123456789",
        "status": "measured",
        "metrics": metrics,
    }


SPLIT = {"airline": HAIKU, "retail": LUNA, "telecom": TERRA}


def test_the_report_of_the_test_says_who_won_and_reads_the_same_from_a_file() -> None:
    found = summary("test", SPLIT)
    text = "\n".join(tau_block(found, "tau-bench"))
    assert text == "\n".join(tau_block(json.loads(json.dumps(found, sort_keys=True)), "tau-bench"))
    assert "The router won by the rule of ADR 0051" in text
    assert "GPT-6.1 Terra, which solved 60, and the router solved 58 and cost 60% less" in text
    assert "| 'economy' | 75 | 77.3%" in text
    assert "| GPT-6 Luna | 10 of 25 | 0.40 | 19 of 25 | 0.40 | 8 of 25 | 0.40 |" in text
    assert "| retail | GPT-6 Luna | GPT-6.1 Terra | GPT-6.1 Terra 0.80, GPT-6 Luna 0.50 |" in text
    assert "it would have served GPT-6.1 Terra in every domain, which by their own runs" in text
    assert (
        "is Claude Haiku 5.5 in airline, GPT-6 Luna in retail and GPT-6.1 Terra in telecom" in text
    )


def test_the_report_of_the_learning_half_says_when_there_is_nothing_to_test() -> None:
    nothing = "\n".join(tau_block(summary("learn", dict.fromkeys(DOMAINS, TERRA)), "learned"))
    assert "routing had nothing to win here" in nothing
    assert "kept in `docs/results/learned/`" in nothing
    assert "nothing to win" not in "\n".join(tau_block(summary("learn", SPLIT), "learned"))


def test_the_results_page_has_both_parts(tmp_path: Any) -> None:
    for folder, part in (("tau-bench-learn", "learn"), ("tau-bench", "test")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "summary.json").write_text(json.dumps(summary(part, SPLIT)))
    page = readme_block(tmp_path)
    assert page.index("The router won") < page.index("tau-bench-learn")
