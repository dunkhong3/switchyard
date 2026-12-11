"""Labelling answers by hand, which calibrates the judge (design section 14.5, H5)."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import click
import typer

from switchyard.cli.runtime import load_all, load_env
from switchyard.core.config import SwitchyardConfig
from switchyard.core.errors import SpendRefused
from switchyard.core.judging import CONTEXT_CHARS, clip, grade, rubric
from switchyard.cost.catalog import Catalog
from switchyard.cost.money import usd_to_nusd
from switchyard.evals.labels import (
    CALIBRATED_KAPPA,
    Item,
    candidates,
    compare,
    labels,
    pick,
    reasons,
    store,
)
from switchyard.evals.spend import SpendGuard, worst_case_nusd
from switchyard.execution.audits import JUDGE_MAX_OUTPUT_TOKENS, Ask, ask_judge, label_for
from switchyard.execution.feedback import record
from switchyard.execution.gateway import Gateway
from switchyard.telemetry.ledger.db import make_engine
from switchyard.telemetry.ledger.migrate import migrate

label_app = typer.Typer(
    help="Label answers by hand, which calibrates the judge.", no_args_is_help=True
)
CHOICES = {"a": "accept", "p": "partial", "r": "reject"}


async def _session(cfg: SwitchyardConfig, app: str, n: int, seed: int, width: int) -> None:
    await asyncio.to_thread(migrate, cfg.storage.db_url)
    engine = make_engine(cfg.storage.db_url)
    try:
        version = f"rubric_{cfg.evals.judge.rubric_version}"
        items = pick(await candidates(engine, app, version), n, seed)
        done = await labels(engine, "human")
        todo = [i for i in items if i.request_id not in done]
        typer.echo(
            f"{len(items) - len(todo)} of {len(items)} answers of app '{app}' are labelled. "
            "Grade each as the judge would, on whether it is correct, complete and helpful, "
            "given its instructions and what its tools returned."
        )
        for k, item in enumerate(todo, start=len(items) - len(todo) + 1):
            typer.echo(f"\n{'=' * 30} {k} of {len(items)} {'=' * 30}")
            typer.echo(f"Request\n{clip(item.context or item.question, width)}\n")
            typer.echo(f"Answer\n{clip(item.answer, width)}\n")
            choice = await asyncio.to_thread(
                click.prompt,
                "Accept, partial, reject, skip or quit",
                type=click.Choice(["a", "p", "r", "s", "q"], case_sensitive=False),
            )
            if choice == "q":
                break
            if choice in CHOICES:
                await store(engine, item.request_id, CHOICES[choice], datetime.now(UTC))
    finally:
        await engine.dispose()


@label_app.command("start")
def start(
    app: str = typer.Option("lha", help="The app whose captured answers to label"),
    n: int = typer.Option(150, help="How many answers to label in all"),
    seed: int = typer.Option(0, help="Fixes the order, so a stopped session goes on where it was"),
    width: int = typer.Option(
        CONTEXT_CHARS, help="Characters of the request and answer to show, all the judge reads"
    ),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Show answers blind and one at a time, and record each verdict as a 'human' label."""
    cfg, _ = load_all(config)
    asyncio.run(_session(cfg, app, n, seed, width))


async def judge_items(
    gw: Gateway, items: list[Item], guard: SpendGuard, catalog: Catalog, ask: Ask = ask_judge
) -> tuple[int, str | None]:
    """Ask the judge for a grade of each item, through the spend guard, and store each as a
    'judge' label, returning how many were graded and why it stopped early, if it did."""
    model = gw.config.evals.judge.model
    entry = catalog.get(model)
    version = f"rubric_{gw.config.evals.judge.rubric_version}"
    graded = 0
    for item in items:
        prompt = rubric(version).format(
            question=item.question, context=item.context, answer=item.answer
        )
        worst = (
            worst_case_nusd(
                entry,
                input_tokens=len(prompt) // 3 + 64,
                max_output_tokens=JUDGE_MAX_OUTPUT_TOKENS,
            )
            if entry is not None
            else 0
        )
        try:
            held = guard.reserve(worst)
        except SpendRefused as exc:
            return graded, exc.message
        try:
            text, cost = await ask(gw, prompt)
        except Exception:
            guard.settle(held, worst)  # a failed call may still have been billed
            raise
        guard.settle(held, cost)
        value = grade(text)
        if value is not None:
            await record(
                gw,
                request_id=item.request_id,
                source="judge",
                label=label_for(value),
                score=value / 10.0,
                reason=version,
            )
            graded += 1
    return graded, None


def to_grade(
    items: list[Item], person: Mapping[str, str], judged: Mapping[str, str | None], version: str
) -> list[Item]:
    """The answers the rater labelled that the judge has not graded with this rubric, so a new
    rubric grades them all again, leaving out private ones, which never go to a judge."""
    return [
        i
        for i in items
        if i.request_id in person
        and judged.get(i.request_id) != version
        and i.sensitivity != "private"
    ]


async def _judge(
    cfg: SwitchyardConfig, catalog: Catalog, app: str, max_usd: float, rater: str
) -> None:
    env = dict(os.environ)
    run_id = "labels-judge-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    guard = SpendGuard(env, run_cap_nusd=usd_to_nusd(Decimal(repr(max_usd))), run_id=run_id)
    if (blocked := guard.blocked()) is not None:
        typer.echo(f"error: {blocked}", err=True)
        raise typer.Exit(2)
    gw = Gateway(cfg, catalog, env=env)
    await gw.start()
    try:
        version = f"rubric_{cfg.evals.judge.rubric_version}"
        items = await candidates(gw.db, app, version)
        todo = to_grade(items, await labels(gw.db, rater), await reasons(gw.db, "judge"), version)
        count, stopped = await judge_items(gw, todo, guard, catalog)
    finally:
        await gw.stop()
    spent = guard.run_spent_nusd / 1e9
    typer.echo(f"graded {count} of {len(todo)} answers for {spent:.4f} dollars")
    if stopped:
        typer.echo(f"stopped early: {stopped}", err=True)


@label_app.command("judge")
def judge_cmd(
    app: str = typer.Option("lha", help="The app whose labelled answers to grade"),
    max_usd: float = typer.Option(1.0, help="Most the judge may spend, through the spend guard"),
    rater: str = typer.Option("human", help="Whose labelled answers to grade, or model_review"),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Grade every answer a person labelled that the judge has not graded with the audit rubric."""
    load_env()
    cfg, catalog = load_all(config)
    asyncio.run(_judge(cfg, catalog, app, max_usd, rater))


async def _report(cfg: SwitchyardConfig, rater: str) -> dict[str, Any]:
    engine = make_engine(cfg.storage.db_url)
    try:
        person = await labels(engine, rater)
        report = {
            "rater": rater,
            "labelled": len(person),
            "calibrated_at_kappa": CALIBRATED_KAPPA,
            "judge": compare(person, await labels(engine, "judge")),
            "verifier": compare(person, await labels(engine, "verifier")),
        }
    finally:
        await engine.dispose()
    return report


def _show(name: str, result: dict[str, Any], rows: str = "person") -> None:
    if not result["answers"]:
        typer.echo(f"{name}: no answer labelled by both yet")
        return
    k = result["kappa"]
    typer.echo(
        f"{name}: {result['answers']} answers, agreement {result['agreement']:.0%}, kappa "
        + (f"{k:.2f}" if k is not None else "undefined")
        + (", calibrated" if result["calibrated"] else ", not calibrated")
    )
    for mine, row in result["confusion"].items():
        typer.echo(
            f"  {rows} {mine:<8}" + "".join(f"  {theirs} {n:>3}" for theirs, n in row.items())
        )


@label_app.command("report")
def report_cmd(
    out: Path = typer.Option(Path("var/reports/labels"), help="Folder for report.json"),
    rater: str = typer.Option("human", help="Whose labels to compare, or model_review"),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Compare a person's labels with the judge's and the verifier's, with kappa and a confusion matrix."""
    cfg, _ = load_all(config)
    report = asyncio.run(_report(cfg, rater))
    who = "a person" if rater == "human" else f"the source '{rater}'"
    typer.echo(f"{report['labelled']} answers labelled by {who}")
    rows = "person" if rater == "human" else rater
    _show("judge", report["judge"], rows)
    _show("verifier", report["verifier"], rows)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
