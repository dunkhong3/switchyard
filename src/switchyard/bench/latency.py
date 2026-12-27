"""How far off our estimate of a hosted call's time is, before and after it learns from the ledger (M37).

Until now every hosted model had the same guess, which was 800 ms to the
first token, 60 tokens a second after that and a little for the prompt.
This test reads the finished calls that ledgers of this machine hold, in the
order they were made, and splits each model's calls into an earlier and a
later half. The later half is what the estimates are tested on. The old
guess never changes, the prior is a line fitted to the last calls of the
earlier half, as the catalog's is, and the ledger's estimate is the
gateway's own `Speeds`, which knows only the calls made before the one it
is asked about. All three are told how many tokens the model wrote, which
nobody knows when a request is routed, so the test asks them once more with
the length that the catalog expects.

It also fits the priors that `catalog/models.yaml` holds, to the last calls
of every model that has enough of them.
"""

from __future__ import annotations

import sqlite3
import statistics
from collections import defaultdict
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from switchyard.bench.publish import report_markdown
from switchyard.bench.runs import Run, environment
from switchyard.cost.catalog import Catalog, CatalogEntry, LatencyPrior
from switchyard.execution.speeds import LEAST, REFIT_EVERY, WINDOW, Answer, Speeds, fit
from switchyard.routing.latency import (
    DEFAULT_OUTPUT_TPS,
    DEFAULT_TTFT_MS,
    PREFILL_TPS,
    Speed,
    catalog_speed,
)

# How many of a model's last calls its prior is fitted to, and how many it needs to be tested.
PRIOR_CALLS = 500
ENOUGH = 200


@dataclass(frozen=True)
class Call:
    """One finished call, as its ledger has it."""

    request_id: str
    provider_id: str
    model: str
    task: str
    input_tokens: int
    answer: Answer


def read_calls(ledgers: Sequence[Path], catalog: Catalog) -> dict[tuple[str, str], list[Call]]:
    """The finished calls of every priced model, by provider and model, oldest first.

    A model without a price is one of ours, whose time depends on what else its backend is doing.
    A ledger may start as a copy of another, so a call that several of them hold counts once.
    """
    found: dict[tuple[str, int], Call] = {}
    q = (
        "SELECT a.request_id, a.n, a.backend_id, a.model, r.task, a.input_tokens, "
        "a.output_tokens, a.total_ms, a.ttft_ms FROM attempts a "
        "JOIN requests r ON r.id = a.request_id WHERE a.status = 'ok' AND a.output_tokens > 0 "
        "AND a.total_ms > 0 AND r.usage_estimated = 0"
    )
    for ledger in ledgers:
        with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            for request_id, n, provider, model, task, given, wrote, total, ttft in conn.execute(q):
                entry = catalog.get(model)
                if entry is None or not entry.price.priced or entry.provider_family == "fake":
                    continue
                answer = Answer(wrote, total, ttft)
                found[request_id, n] = Call(
                    request_id, provider, model, task or "default", given or 0, answer
                )
    calls: dict[tuple[str, str], list[Call]] = defaultdict(list)
    for key in sorted(found):
        call = found[key]
        calls[call.provider_id, call.model].append(call)
    return dict(calls)


def old_guess(call: Call, tokens: float) -> float:
    """What every hosted model got until this change, whatever it was."""
    prompt = call.input_tokens / PREFILL_TPS * 1000.0
    return DEFAULT_TTFT_MS + prompt + tokens / DEFAULT_OUTPUT_TPS * 1000.0


def on_line(speed: Speed, tokens: float) -> float:
    return speed.ttft_ms + tokens / speed.output_tps * 1000.0


def errors(pairs: Sequence[tuple[float, float]]) -> dict[str, float]:
    """How far a set of estimates is off, as a share of the real time and in seconds."""
    return {
        "off": statistics.median(abs(said - took) / took for said, took in pairs),
        "off_s": statistics.fmean(abs(said - took) for said, took in pairs) / 1000.0,
    }


def with_prior(entry: CatalogEntry, speed: Speed) -> CatalogEntry:
    prior = LatencyPrior(ttft_ms_p50=speed.ttft_ms, output_tps_p50=speed.output_tps)
    return entry.model_copy(update={"latency_prior": prior})


def prior_from(calls: Sequence[Call]) -> Speed:
    """The line of a model's last calls, which starts from the old guess and not from a prior."""
    return fit([c.answer for c in calls[-PRIOR_CALLS:]], catalog_speed(None))


def test_model(calls: Sequence[Call], entry: CatalogEntry) -> dict[str, Any]:
    """One model's errors on the later half of its calls, under each estimate."""
    earlier, later = calls[: len(calls) // 2], calls[len(calls) // 2 :]
    prior = prior_from(earlier)
    speeds = Speeds(Catalog([with_prior(entry, prior)], "test"))
    for call in earlier:
        speeds.observe(call.provider_id, call.model, call.answer)
    said: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for call in later:
        learned = speeds.get(call.provider_id, call.model) or prior
        ways: dict[str, Callable[[float], float]] = {
            "guess": lambda n, c=call: old_guess(c, n),
            "prior": lambda n: on_line(prior, n),
            "ledger": lambda n, s=learned: on_line(s, n),
        }
        for name, estimate in ways.items():
            said[name].append((estimate(call.answer.tokens), call.answer.total_ms))
            expected = estimate(entry.output_tokens_for(call.task))
            said[f"{name}_expected"].append((expected, call.answer.total_ms))
        speeds.observe(call.provider_id, call.model, call.answer)
    return {
        "tested": len(later),
        "took_s": statistics.median(c.answer.total_ms for c in later) / 1000.0,
        "wrote": statistics.median(c.answer.tokens for c in later),
        **{name: errors(pairs) for name, pairs in said.items()},
    }


def run_latency(
    ledgers: Sequence[Path], catalog: Catalog, *, root: Path = Path("results")
) -> dict[str, Any]:
    missing = [str(p) for p in ledgers if not p.exists()]
    if missing:
        raise ValueError(f"no ledger at {', '.join(missing)}")
    calls = read_calls(ledgers, catalog)
    enough = {key: found for key, found in calls.items() if len(found) >= ENOUGH}
    if not enough:
        raise ValueError(f"no hosted model has {ENOUGH} finished calls in these ledgers")
    # `captured` tells `make reproduce` that this reads traffic only this machine has.
    run = Run("latency", root=root, settings={"captured": "its own ledgers"})
    models: list[dict[str, Any]] = []
    for (provider, model), found in sorted(enough.items(), key=lambda kv: kv[0][1]):
        entry = catalog.entries[model]
        last = prior_from(found)
        models.append(
            {
                "model": model,
                "provider": provider,
                "calls": len(found),
                "longest_prompt": max(c.input_tokens for c in found),
                "longest_answer": max(c.answer.tokens for c in found),
                "latency_prior": {"ttft_ms_p50": last.ttft_ms, "output_tps_p50": last.output_tps},
                **test_model(found, entry),
            }
        )
    names = ("guess", "prior", "ledger", "guess_expected", "ledger_expected")
    metrics: dict[str, Any] = {
        "calls": sum(m["calls"] for m in models),
        "tested": sum(m["tested"] for m in models),
        "window": WINDOW,
        "least": LEAST,
        "refit_every": REFIT_EVERY,
        "prior_calls": PRIOR_CALLS,
        # Each model counts the same here, however many calls it has.
        "typical_off": {n: statistics.median(m[n]["off"] for m in models) for n in names},
        "models": models,
    }
    summary = run.finish("measured", metrics, environment_=environment())
    (run.folder / "report.md").write_text(report_markdown(summary))
    return summary
