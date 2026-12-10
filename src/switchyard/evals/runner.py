"""The matrix runner, which answers every item of every suite with every model (design section 14.3).

Calls go through the gateway as app `eval` with pinned models, so evals
exercise the same code paths and ledger as real traffic. Every answer is
cached, every paid call first reserves its worst case with the spend guard,
finished cells are appended to `cells.jsonl` as they complete so an
interrupted run resumes where it stopped, asking again only for the cells
whose call failed or was refused, and the run ends with
`matrix.parquet` and `run.json` in its output folder.
"""

from __future__ import annotations

import asyncio
import json
import math
import platform
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx

import switchyard
from switchyard.core.config import SwitchyardConfig
from switchyard.core.errors import SpendRefused
from switchyard.core.types import Usage
from switchyard.cost.catalog import Catalog, CatalogEntry
from switchyard.cost.estimate import estimate_api_cost_usd, usage_cost
from switchyard.cost.money import usd_to_nusd
from switchyard.evals import judge
from switchyard.evals.cache import DEFAULT_PATH as CACHE_PATH
from switchyard.evals.cache import ResponseCache, cache_key
from switchyard.evals.scorers import (
    JUDGE_SCORERS,
    SCORER_VERSION,
    Answer,
    acceptable,
    rule_for,
    score,
    spec_for,
)
from switchyard.evals.spend import DEFAULT_PATH as SPEND_PATH
from switchyard.evals.spend import SpendGuard, worst_case_nusd
from switchyard.evals.suites import SUITES_DIR, Item, Skipped, Suite, build, load_suites

RETRY_STATUSES = frozenset({429, 503, 529})
RETRIES = 4
MAX_WAIT_S = 5.0


class PreflightRefused(Exception):
    """The run's estimated cost is over what it may spend, and `--yes` was not given."""


@dataclass
class RunSettings:
    suites: list[str]
    models: list[str]
    out_dir: Path
    repeats: int = 1
    concurrency: int = 16
    max_usd: float | None = None
    yes: bool = False
    app: str = "eval"
    cache_path: Path = CACHE_PATH
    spend_path: Path = SPEND_PATH
    suites_dir: Path = SUITES_DIR
    judge_model: str | None = None
    reference_model: str | None = None
    run_id: str | None = None
    # Suites built in code, such as the synthetic families of the bootstrap,
    # which are never written to datasets/suites.
    extra_suites: dict[str, Suite] = field(default_factory=lambda: dict[str, Suite]())


@dataclass(frozen=True)
class ModelInfo:
    model: str
    upstream: str
    provider_id: str
    paid: bool
    entry: CatalogEntry | None


def model_info(config: SwitchyardConfig, catalog: Catalog, model: str) -> ModelInfo:
    binding = next((b for b in config.bindings_for(model) if b.enabled), None)
    if binding is None:
        raise ValueError(f"model {model} is not configured")
    provider = config.provider(binding.provider)
    if provider is None:
        raise ValueError(f"model {model} names unknown provider {binding.provider}")
    entry = catalog.with_overrides(model, binding.overrides) if model in catalog else None
    return ModelInfo(model, binding.upstream or model, provider.id, provider.paid, entry)


def request_body(suite: Suite, item: Item, model: str, repeat: int) -> dict[str, Any]:
    params = suite.params
    body: dict[str, Any] = {
        "model": model,
        "messages": item.messages,
        "max_completion_tokens": int(params.get("max_output_tokens", 1024)),
    }
    if "temperature" in params:
        body["temperature"] = params["temperature"]
    if params.get("logprobs"):
        body["logprobs"] = True
    if item.tools:
        body["tools"] = item.tools
    if item.response_format:
        body["response_format"] = item.response_format
    meta = {
        "eval_item_id": f"{suite.name}:{item.id}",
        "eval_task": item.task or suite.task,
        "eval_repeat": str(repeat),
    }
    gold = item.gold_text()
    if gold is not None:
        meta["eval_gold"] = gold
    if item.choices:
        meta["eval_choices"] = "|".join(item.choices)
    body["metadata"] = meta
    return body


def logprob_summary(raw: Any) -> dict[str, float]:
    """The mean and lowest token log-probability of an answer, which the logprob verifier reads."""
    content = (raw or {}).get("content") if isinstance(raw, dict) else None
    values = [float(t["logprob"]) for t in content or [] if isinstance(t, dict) and "logprob" in t]
    if not values:
        return {}
    return {"mean_logprob": sum(values) / len(values), "min_logprob": min(values)}


def prompt_tokens(body: Mapping[str, Any]) -> int:
    """A deliberately high count of the prompt, at three characters per token, for worst cases."""
    text = json.dumps([body.get("messages"), body.get("tools")])
    return math.ceil(len(text) / 3)


def cell_key(cell: Mapping[str, Any]) -> tuple[str, str, str, int]:
    return (str(cell["suite"]), str(cell["item_id"]), str(cell["model"]), int(cell["repeat"]))


def finished(cell: Mapping[str, Any]) -> bool:
    """Whether a resumed run may keep a cell, which it may unless its call failed or the spend
    guard refused it, because a larger cap or a working upstream may answer it next time."""
    return "error" not in cell and not str(cell.get("skipped") or "").startswith("spend refused")


def read_cells(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def git_sha() -> str | None:
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=False
        )
    except OSError:
        return None
    return done.stdout.strip() or None


@dataclass
class RunResult:
    run_id: str
    out_dir: Path
    cells: list[dict[str, Any]]
    skipped: dict[str, str]
    refusals: int
    spent_usd: float


@dataclass
class Runner:
    settings: RunSettings
    config: SwitchyardConfig
    catalog: Catalog
    client: httpx.AsyncClient
    env: Mapping[str, str]
    headers: dict[str, str] = field(default_factory=lambda: dict[str, str]())

    def __post_init__(self) -> None:
        self.run_id = self.settings.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        self.cache = ResponseCache(self.settings.cache_path)
        cap = (
            None
            if self.settings.max_usd is None
            else usd_to_nusd(Decimal(str(self.settings.max_usd)))
        )
        self.guard = SpendGuard(
            self.env, run_cap_nusd=cap, path=self.settings.spend_path, run_id=self.run_id
        )
        self._write_lock = asyncio.Lock()
        self.infos: dict[str, ModelInfo] = {}

    def info(self, model: str) -> ModelInfo:
        if model not in self.infos:
            self.infos[model] = model_info(self.config, self.catalog, model)
        return self.infos[model]

    async def call(
        self, model: str, body: dict[str, Any], repeat: int
    ) -> tuple[dict[str, Any], bool]:
        """One answer from the cache or, after the spend guard agrees, from the gateway."""
        info = self.info(model)
        key = cache_key(model, info.upstream, body, repeat)
        hit = self.cache.get(key)
        if hit is not None:
            return hit, True
        reservation = None
        if info.paid and info.entry is not None:
            worst = worst_case_nusd(
                info.entry,
                input_tokens=prompt_tokens(body),
                max_output_tokens=int(body.get("max_completion_tokens", 1024)),
            )
            reservation = self.guard.reserve(worst)
        started = time.perf_counter()
        try:
            resp = await self._post(body)
        except Exception:
            if reservation is not None:
                self.guard.release(reservation)
            raise
        total_ms = (time.perf_counter() - started) * 1000.0
        if resp.status_code != 200:
            if reservation is not None:
                self.guard.release(reservation)
            raise RuntimeError(f"gateway answered {resp.status_code}: {resp.text[:300]}")
        data: dict[str, Any] = resp.json()
        message = data["choices"][0]["message"]
        usage = data.get("usage") or {}
        record = {
            "text": message.get("content") or "",
            "tool_calls": [
                {"name": c["function"]["name"], "arguments": c["function"].get("arguments", "{}")}
                for c in message.get("tool_calls") or []
            ],
            "finish_reason": data["choices"][0].get("finish_reason"),
            "input_tokens": int(usage.get("prompt_tokens", 0)),
            "cached_input_tokens": int(
                (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            ),
            "output_tokens": int(usage.get("completion_tokens", 0)),
            "total_ms": round(total_ms, 1),
            "request_id": resp.headers.get("x-switchyard-request-id"),
            **logprob_summary(data["choices"][0].get("logprobs")),
            "served_by": resp.headers.get("x-switchyard-model"),
        }
        if reservation is not None:
            self.guard.settle(reservation, self.cost_nusd(model, record))
        self.cache.put(key, model, record)
        return record, False

    async def _post(self, body: dict[str, Any]) -> httpx.Response:
        """Send one request, waiting out the gateway's own back-pressure a few times before giving up."""
        headers = {**self.headers, "x-switchyard-app": self.settings.app}
        resp = await self.client.post("/v1/chat/completions", json=body, headers=headers)
        for _ in range(RETRIES):
            if resp.status_code not in RETRY_STATUSES:
                break
            await asyncio.sleep(min(MAX_WAIT_S, float(resp.headers.get("retry-after", "1"))))
            resp = await self.client.post("/v1/chat/completions", json=body, headers=headers)
        return resp

    def cost_nusd(self, model: str, record: Mapping[str, Any]) -> int:
        """The answer's cost from its stored token counts and today's catalog."""
        entry = self.info(model).entry
        if entry is None:
            return 0
        usage = Usage(
            input_tokens=int(record["input_tokens"]),
            cached_input_tokens=min(
                int(record["cached_input_tokens"]), int(record["input_tokens"])
            ),
            output_tokens=int(record["output_tokens"]),
        )
        return usage_cost(entry, usage).total_nusd

    async def _judge(self, suite: Suite, item: Item, repeat: int, candidate: str) -> dict[str, Any]:
        spec = spec_for(item, suite)
        judge_model = self.settings.judge_model
        if judge_model is None:
            return {"skipped": "no judge model was given", "score": 0}
        question = str(item.meta.get("question") or item.messages[-1]["content"])

        def asker(n: int) -> judge.Ask:
            async def ask(prompt: str) -> str:
                body = {
                    "model": judge_model,
                    "messages": [{"role": "user", "content": prompt}],
                    # Current judge models think by default and their thinking counts against
                    # this limit, which at 64 tokens left no room for the verdict, while the
                    # OpenAI format cannot switch thinking off for every provider alike.
                    "max_completion_tokens": 2048,
                    "temperature": 0,
                    "metadata": {
                        "eval_item_id": f"judge:{suite.name}:{item.id}:{n}",
                        "eval_task": "judge",
                        "eval_repeat": str(repeat),
                    },
                }
                record, _ = await self.call(judge_model, body, repeat)
                return str(record["text"])

            return ask

        if spec.get("type") == "judge_rubric":
            text = await asker(0)(
                # An eval item is one prompt, so 'rubric_v2' reads it as its whole request.
                judge.rubric(str(spec.get("rubric", "rubric_v1"))).format(
                    question=question, context=question, answer=candidate
                )
            )
            value = judge.grade(text)
            return {"grade": value, "score": int((value or 0) >= int(spec.get("pass_grade", 7)))}
        # A personal suite's reference is the answer its app actually used (design section 14.1).
        reference = item.gold_text() if spec.get("reference") == "gold" else None
        if reference is None:
            reference_model = self.settings.reference_model
            if reference_model is None:
                return {"skipped": "no reference model was given", "score": 0}
            ref, _ = await self.call(
                reference_model, request_body(suite, item, reference_model, 0), 0
            )
            reference = str(ref["text"])
        verdict = await judge.pairwise(
            asker(1),
            asker(2),
            question=question,
            candidate=candidate,
            reference=reference,
            name=str(spec.get("rubric", "pairwise_v1")),
        )
        return {
            "judge": verdict.outcome,
            "judge_consistent": verdict.consistent,
            "score": int(verdict.outcome != "loss"),
        }

    async def cell(self, suite: Suite, item: Item, model: str, repeat: int) -> dict[str, Any]:
        cell: dict[str, Any] = {
            "run_id": self.run_id,
            "suite": suite.name,
            "item_id": item.id,
            "model": model,
            "repeat": repeat,
            "task": item.task or suite.task,
            "structured": item.response_format is not None,
            "scorer_version": SCORER_VERSION,
        }
        try:
            record, cached = await self.call(
                model, request_body(suite, item, model, repeat), repeat
            )
        except SpendRefused as exc:
            return {**cell, "skipped": f"spend refused: {exc.message}"}
        except (httpx.HTTPError, RuntimeError, KeyError, ValueError) as exc:
            return {**cell, "error": f"{type(exc).__name__}: {exc}"[:500]}
        answer = Answer(
            str(record["text"]), list(record["tool_calls"]), record.get("finish_reason")
        )
        spec = spec_for(item, suite)
        try:
            if spec.get("type") in JUDGE_SCORERS:
                outputs = await self._judge(suite, item, repeat, answer.text)
            else:
                # Scoring can be slow, as with sympy or a sandbox, so it runs off
                # the event loop, which an in-process gateway shares with us.
                outputs = await asyncio.to_thread(score, answer, item, suite)
        except SpendRefused as exc:
            outputs = {"skipped": f"spend refused: {exc.message}", "score": 0}
        ok = None if "skipped" in outputs else acceptable(rule_for(item, suite), outputs)
        return {
            **cell,
            "text": answer.text,
            "tool_calls": json.dumps(answer.tool_calls, sort_keys=True),
            "input_tokens": record["input_tokens"],
            "cached_input_tokens": record["cached_input_tokens"],
            "output_tokens": record["output_tokens"],
            "cost_usd": self.cost_nusd(model, record) / 1e9,
            "total_ms": record["total_ms"],
            "mean_logprob": record.get("mean_logprob"),
            "score": outputs.get("score"),
            "acceptable": ok,
            "outputs": json.dumps(outputs, sort_keys=True, default=str),
            "judge": outputs.get("judge"),
            "judge_consistent": outputs.get("judge_consistent"),
            "cached": cached,
            "skipped": outputs.get("skipped"),
        }

    def preflight(self, plan: list[tuple[Suite, Item, str, int]]) -> float:
        """The run's expected cost, which must fit in what it may spend unless `--yes` was given."""
        total = 0.0
        for suite, item, model, repeat in plan:
            info = self.info(model)
            if not info.paid or info.entry is None:
                continue
            body = request_body(suite, item, model, repeat)
            total += estimate_api_cost_usd(
                info.entry,
                input_tokens=prompt_tokens(body),
                expected_cached=0,
                planned_writes={},
                expected_output=info.entry.output_tokens_for(item.task or suite.task),
            )
        if total > 0 and not self.settings.yes:
            reason = self.guard.blocked()
            room = 0.0 if reason else max(0, self.guard.headroom_nusd()) / 1e9
            if total > room:
                raise PreflightRefused(
                    f"the run is expected to cost ${total:.4f} but may spend ${room:.4f}"
                    + (f" ({reason})" if reason else "")
                    + ", so it was not started; pass --yes to run what fits"
                )
        return total

    async def run(self) -> RunResult:
        out = self.settings.out_dir
        out.mkdir(parents=True, exist_ok=True)
        suites = {**load_suites(self.settings.suites_dir), **self.settings.extra_suites}
        skipped: dict[str, str] = {}
        plan: list[tuple[Suite, Item, str, int]] = []
        for name in self.settings.suites:
            suite = suites.get(name)
            if suite is None:
                skipped[name] = "no such suite"
                continue
            built = build(suite)
            if isinstance(built, Skipped):
                skipped[name] = built.reason
                continue
            for item in built:
                for model in self.settings.models:
                    for repeat in range(self.settings.repeats):
                        plan.append((suite, item, model, repeat))
        cells_path = out / "cells.jsonl"
        done = {cell_key(c) for c in read_cells(cells_path) if finished(c)}
        todo = [p for p in plan if (p[0].name, p[1].id, p[2], p[3]) not in done]
        started = datetime.now(UTC)
        estimate = self.preflight(todo)
        gate = asyncio.Semaphore(max(1, self.settings.concurrency))

        async def one(suite: Suite, item: Item, model: str, repeat: int) -> None:
            async with gate:
                cell = await self.cell(suite, item, model, repeat)
            async with self._write_lock:
                with cells_path.open("a") as handle:
                    handle.write(json.dumps(cell, sort_keys=True, default=str) + "\n")

        await asyncio.gather(*(one(*p) for p in todo))
        cells = read_cells(cells_path)
        latest: dict[tuple[str, str, str, int], dict[str, Any]] = {}
        for c in cells:
            latest[cell_key(c)] = c
        final = sorted(latest.values(), key=cell_key)
        write_matrix(out / "matrix.parquet", final)
        spent = self.guard.run_spent_nusd / 1e9
        meta = {
            "run_id": self.run_id,
            "started_at": started.isoformat(timespec="seconds"),
            "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_sha": git_sha(),
            "versions": {"switchyard": switchyard.__version__, "python": platform.python_version()},
            "hardware": {"machine": platform.machine(), "system": platform.system()},
            "settings": {
                "suites": self.settings.suites,
                "models": self.settings.models,
                "repeats": self.settings.repeats,
                "concurrency": self.settings.concurrency,
                "max_usd": self.settings.max_usd,
                "judge_model": self.settings.judge_model,
                "reference_model": self.settings.reference_model,
            },
            "estimated_usd": round(estimate, 6),
            "spent_usd": round(spent, 9),
            "cells": len(final),
            "cache_hits": self.cache.hits,
            "refusals": self.guard.refusals,
            "skipped_suites": skipped,
        }
        (out / "run.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        self.cache.close()
        return RunResult(self.run_id, out, final, skipped, self.guard.refusals, spent)


def write_matrix(path: Path, cells: list[dict[str, Any]]) -> None:
    import pandas as pd

    frame: Any = pd.DataFrame(cells)
    frame.to_parquet(path, index=False)
