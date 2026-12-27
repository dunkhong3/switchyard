"""What the gateway works out about a hosted model's speed from its last answers (M37)."""

from __future__ import annotations

import numpy as np
import pytest

from switchyard.cost.catalog import Catalog, CatalogEntry
from switchyard.execution.speeds import LEAST, WINDOW, Answer, Speeds, fit
from switchyard.routing.latency import DEFAULT_OUTPUT_TPS, DEFAULT_TTFT_MS, Speed, catalog_speed

PRIOR = Speed(ttft_ms=500.0, output_tps=100.0)


def answers(
    seed: int, n: int, start: float, tps: float, shortest: int = 20, longest: int = 1500
) -> list[Answer]:
    """Calls of a model with a known speed, each a tenth or so slower or faster than it."""
    rng = np.random.default_rng(seed)
    tokens = rng.integers(shortest, longest + 1, n)
    times = (start + 1000.0 / tps * tokens) * rng.lognormal(0.0, 0.1, n)
    return [Answer(int(t), float(ms)) for t, ms in zip(tokens, times, strict=True)]


def seconds(speed: Speed, tokens: int) -> float:
    return speed.ttft_ms / 1000.0 + tokens / speed.output_tps


def entry(**prior: float) -> CatalogEntry:
    return CatalogEntry.model_validate(
        {
            "model": "hosted/one",
            "provider_family": "test",
            "as_of": "2026-12-26",
            "source": "a test",
            "latency_prior": prior,
        }
    )


@pytest.mark.parametrize("seed", range(5))
def test_the_line_goes_through_the_middle_of_the_calls(seed: int) -> None:
    calls = answers(seed, WINDOW, start=1200.0, tps=160.0)
    # Five calls that hung for a minute should move it no more than five slow ones.
    hung = [Answer(c.tokens, 60_000.0) for c in calls[:5]] + calls[5:]
    for found in (fit(calls, PRIOR), fit(hung, PRIOR)):
        for tokens in (100, 400, 1000):
            assert seconds(found, tokens) == pytest.approx(1.2 + tokens / 160.0, rel=0.2)


@pytest.mark.parametrize("seed", range(5))
def test_calls_of_one_length_leave_the_speed_after_the_first_token_to_the_prior(seed: int) -> None:
    # A fifth slower than the prior says, which answers of about a hundred tokens cannot say of
    # one with a thousand, so without the prior's three calls that estimate is noise.
    calls = answers(seed, WINDOW, start=600.0, tps=100.0 / 1.2, shortest=95, longest=105)
    found = fit(calls, PRIOR)
    assert seconds(found, 100) == pytest.approx(1.8, rel=0.1)
    assert seconds(found, 1000) == pytest.approx(12.6, rel=0.25)


def test_the_first_token_of_a_streamed_call_says_where_the_line_starts() -> None:
    long = answers(1, 60, start=900.0, tps=120.0, shortest=800, longest=1200)
    streamed = [Answer(a.tokens, a.total_ms, ttft_ms=900.0) for a in long]
    assert fit(streamed, PRIOR).ttft_ms == pytest.approx(900.0, rel=0.05)
    assert fit(streamed, PRIOR).output_tps == pytest.approx(120.0, rel=0.1)


def test_the_prior_stands_until_there_are_enough_answers_and_a_slower_model_is_noticed() -> None:
    speeds = Speeds(Catalog([entry(ttft_ms_p50=500, output_tps_p50=100)], "test"))
    quick = answers(2, WINDOW, start=500.0, tps=100.0)
    for answer in quick[: LEAST - 1]:
        speeds.observe("api", "hosted/one", answer)
    assert speeds.get("api", "hosted/one") is None
    for answer in quick[LEAST - 1 :]:
        speeds.observe("api", "hosted/one", answer)
    before = speeds.get("api", "hosted/one")
    assert before is not None
    assert seconds(before, 300) == pytest.approx(3.5, rel=0.1)
    assert speeds.get("another", "hosted/one") is None
    for answer in answers(3, WINDOW, start=1500.0, tps=33.0):
        speeds.observe("api", "hosted/one", answer)
    after = speeds.get("api", "hosted/one")
    assert after is not None
    assert seconds(after, 300) == pytest.approx(10.6, rel=0.1)


def test_a_call_that_wrote_nothing_or_took_no_time_teaches_nothing() -> None:
    speeds = Speeds(Catalog([entry()], "test"))
    for _ in range(LEAST):
        speeds.observe("api", "hosted/one", Answer(0, 900.0))
        speeds.observe("api", "hosted/one", Answer(50, 0.0))
    assert speeds.recent == {}


def test_a_model_the_catalog_says_nothing_of_starts_from_the_same_guess_as_any_other() -> None:
    assert catalog_speed(None) == Speed(DEFAULT_TTFT_MS, DEFAULT_OUTPUT_TPS)
    assert catalog_speed(entry()) == Speed(DEFAULT_TTFT_MS, DEFAULT_OUTPUT_TPS)
    assert catalog_speed(entry(ttft_ms_p50=300)) == Speed(300.0, DEFAULT_OUTPUT_TPS)
