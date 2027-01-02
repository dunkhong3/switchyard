"""`switchyard bench` and `switchyard report`, which run the experiments and publish their results (design section 15).

Each `bench` command writes a run folder under `results/<experiment>/`, and
`report publish` copies a finished run to `docs/results/<experiment>/`,
refusing one made on a tree with uncommitted changes. `report docs`
renders the README, the guide, the results page and the write-up from their
templates in `docs/templates/`, filling each number from the published
results (ADR 0031), and `report readme` is another name for it.
`bench check` compares the E1 runs of two versions, made in turns on one
machine, and fails when the gateway's added latency grew by more than the
tolerance, which is what the nightly job ends with. `bench parity` sends the same requests routed and
pinned through gateways whose app allows one model and fails when anything
they send upstream differs (M27). `bench signs` reads the sessions that one
model played alone in a run of E7 and says whether the signs of trouble that
move a session mark the ones that failed (M28), and `bench finish` whether
a check at a session's end would catch them (M33). `bench teach` tells the
router how a run's sessions ended, and `bench labels` replays
published results of AgentLoop to compare how much evidence the router should
need before it trusts what it knows of one agent role (M32). `bench cold-start`
replays the first sessions of a new install, to compare the rules by which the
router serves its models and tries them, two other ways to begin in which the
rule of `v1.2.0` overspends (M39), models that get worse or better on the way
(ADR 0054) and prompts that change with every session (ADR 0056), and
`bench new-install` plays a new install live, beside one model alone (M35).
`bench tau-bench` asks whether routing wins on tau-bench, whose agent work we did not write (M36),
and `bench latency` how far off our estimate of a hosted call's time is, before
and after the gateway learns it from its ledger (M37).
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
from pathlib import Path
from typing import TYPE_CHECKING

import typer

from switchyard.bench import (
    breakeven,
    gateway_bench,
    gpu_all,
    parity,
    profiling,
    publish,
    quantization,
    serving,
)
from switchyard.bench.runs import new_run_id

if TYPE_CHECKING:
    from switchyard.bench.replay import Captured
    from switchyard.core.config import SwitchyardConfig

bench_app = typer.Typer(help="Run the benchmark experiments.", no_args_is_help=True)
report_app = typer.Typer(help="Publish benchmark results.", no_args_is_help=True)


def _ints(value: str) -> tuple[int, ...]:
    return tuple(int(v) for v in value.split(",") if v.strip())


def _floats(value: str) -> tuple[float, ...]:
    return tuple(float(v) for v in value.split(",") if v.strip())


def _names(value: str) -> tuple[str, ...]:
    return tuple(v.strip() for v in value.split(",") if v.strip())


def _done(summary: dict[str, object], root: Path) -> None:
    folder = root / str(summary["experiment"]) / str(summary["run_id"])
    typer.echo(
        f"{summary['experiment']} run {summary['run_id']} is {summary['status']}, in {folder}"
    )


@bench_app.command("gateway")
def gateway(
    concurrency: str = typer.Option("1,16,64,256", help="Concurrency levels, separated by commas"),
    duration_s: float = typer.Option(15.0, "--duration-s", help="Seconds per point"),
    repeats: int = typer.Option(3, help="Repetitions of every point"),
    configs: str = typer.Option(",".join(gateway_bench.CONFIGS), help="Configs to compare"),
    embedding_texts: int = typer.Option(200, help="Texts for the embedding cost, 0 to skip"),
    flamegraph: bool = typer.Option(True, help="Try a py-spy flame graph of the gateway"),
    root: Path = typer.Option(Path("results"), help="Where run folders go"),
) -> None:
    """E1, the latency the gateway adds over calling a zero-latency upstream directly."""
    unknown = sorted(set(_names(configs)) - set(gateway_bench.CONFIGS))
    if unknown:
        raise typer.BadParameter(
            f"unknown config: {', '.join(unknown)}; known: {', '.join(gateway_bench.CONFIGS)}",
            param_hint="--configs",
        )
    settings = gateway_bench.E1Settings(
        concurrency=_ints(concurrency),
        duration_s=duration_s,
        repeats=repeats,
        configs=_names(configs),
        embedding_texts=embedding_texts,
        flamegraph=flamegraph,
        root=root,
    )
    _done(asyncio.run(gateway_bench.run_e1(settings)), root)


@bench_app.command("serve")
def serve(
    profile: str = typer.Argument("gpu-24g", help="Serving profile name or path"),
    role: str | None = typer.Option(None, help="The profile's server to measure"),
    rates: str = typer.Option("1,2,4,8", help="Request rates per second"),
    workloads: str = typer.Option("chat,extraction,agent", help="Workloads to send"),
    duration_s: float = typer.Option(300.0, "--duration-s"),
    repeats: int = typer.Option(3),
    usd_per_hour: float | None = typer.Option(None, help="The GPU's hourly price, for $/M tokens"),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Run the pipeline against the fake server"
    ),
    root: Path = typer.Option(Path("results")),
) -> None:
    """E2, how a local server serves each workload across request rates."""
    common = {
        "profile": profile,
        "role": role,
        "workloads": _names(workloads),
        "usd_per_hour": usd_per_hour,
        "root": root,
    }
    settings = (
        serving.ServingSettings.dry(**common)
        if dry_run
        else serving.ServingSettings(
            **common, rates=_floats(rates), duration_s=duration_s, repeats=repeats
        )
    )
    _done(asyncio.run(serving.run_e2(settings)), root)


@bench_app.command("quantization")
def quantization_cmd(
    forms: Path = typer.Argument(
        quantization.FORMS, help="The file that names a model's forms and how each is served"
    ),
    suites: str = typer.Option("smoke,gsm8k,ifeval,bfcl,extract_synth"),
    usd_per_hour: float | None = typer.Option(None, help="The GPU's hourly price"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Compare the fake models instead"),
    root: Path = typer.Option(Path("results")),
) -> None:
    """E3, what each quantized form of a model loses in quality, on the same items."""
    settings = quantization.QuantizationSettings(
        forms=forms,
        suites=_names(suites),
        usd_per_hour=usd_per_hour,
        dry_run=dry_run,
        root=root,
    )
    _done(asyncio.run(quantization.run_e3(settings)), root)


@bench_app.command("speculative")
def speculative(
    profile: str = typer.Argument("gpu-24g"),
    role: str | None = typer.Option(None),
    methods: str = typer.Option("none,ngram", help="none, ngram, mtp or eagle"),
    draft_model: str | None = typer.Option(None, help="The EAGLE draft model"),
    concurrency: str = typer.Option("1,4,16,64"),
    duration_s: float = typer.Option(120.0, "--duration-s"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    root: Path = typer.Option(Path("results")),
) -> None:
    """E4, when speculative decoding speeds up decoding and when it stops helping."""
    common = {
        "profile": profile,
        "role": role,
        "methods": _names(methods),
        "draft_model": draft_model,
        "root": root,
    }
    settings = (
        serving.SpeculativeSettings.dry(**common)
        if dry_run
        else serving.SpeculativeSettings(
            **common, concurrency=_ints(concurrency), duration_s=duration_s
        )
    )
    _done(asyncio.run(serving.run_e4(settings)), root)


@bench_app.command("breakeven")
def breakeven_cmd(
    e2_summary: Path = typer.Argument(..., help="summary.json of an E2 run"),
    usd_per_hour: float = typer.Option(..., help="The GPU's fixed cost per hour"),
    hosted_model: str = typer.Option(..., help="The hosted equivalent's name"),
    input_per_mtok: float = typer.Option(..., help="Its price per million input tokens"),
    output_per_mtok: float = typer.Option(..., help="Its price per million output tokens"),
    energy_usd: float = typer.Option(0.0, help="Marginal energy cost of one local request"),
    root: Path = typer.Option(Path("results")),
) -> None:
    """E9, the utilization at which serving a model ourselves costs less than a hosted API."""
    settings = breakeven.BreakEvenSettings(
        e2_summary=str(e2_summary),
        fixed_usd_per_hour=usd_per_hour,
        hosted=breakeven.Hosted(input_per_mtok, output_per_mtok),
        hosted_model=hosted_model,
        energy_usd_per_request=energy_usd,
    )
    _done(breakeven.run_e9(settings, root), root)


def _captured(
    cfg: SwitchyardConfig, app: str | None, since: str, sessions: int | None, seed: int
) -> Captured | None:
    """The captured sessions of an app to replay, or None when no app is named."""
    if app is None:
        return None
    from datetime import UTC, datetime

    from switchyard.bench.replay import Captured, captured_sessions
    from switchyard.cli.dataset_cmds import since_moment

    moment = since_moment(since, datetime.now(UTC))
    chosen = captured_sessions(cfg, app, moment, limit=sessions, seed=seed)
    if not chosen:
        raise typer.BadParameter(f"the app {app!r} has no judged sessions captured since {since}")
    return Captured(app, chosen)


TASKS_HELP = "all, a level such as l2, task IDs, variants:40:1, or none"
CAPTURED_HELP = "An app whose captured sessions to replay as well, such as lha"
SINCE_HELP = "How far back to take captured sessions from, such as 14d"
SESSIONS_HELP = "How many captured sessions to draw at random, all of them by default"


def _thresholds(text: str) -> dict[str, float | int | None]:
    """Escalation settings written as name=value pairs, where 'none' turns a signal off."""
    out: dict[str, float | int | None] = {}
    for pair in _names(text):
        name, _, value = pair.partition("=")
        if not value:
            raise typer.BadParameter(f"{pair} is not name=value", param_hint="--escalation")
        out[name.strip()] = (
            None if value.strip() == "none" else float(value) if "." in value else int(value)
        )
    return out


@bench_app.command("agents")
def agents_cmd(
    frontier: str | None = typer.Option(None, help="The frontier model of 'always_frontier'"),
    cheap: str | None = typer.Option(None, help="The cheapest model, for 'always_cheap'"),
    local_medium: str | None = typer.Option(None, help="The local model of 'always_local_medium'"),
    cascade: str | None = typer.Option(None, help="A cascade policy in the config"),
    escalate: str | None = typer.Option(
        None, help="The strong model that 'escalation' moves a session in trouble to"
    ),
    escalation: str = typer.Option(
        "", help="Thresholds of 'escalation' over the defaults, such as tool_errors=2,retries=3"
    ),
    base: str = typer.Option("economy", help="The policy 'escalation' routes with until then"),
    finish: str | None = typer.Option(
        None,
        "--finish-check",
        help="What 'finish_check' asks before the --cheap model may end a session, as model:rubric "
        "or model:rubric:effort, and --escalate takes over when something is left undone",
    ),
    arms: str | None = typer.Option(
        None,
        help="Only these arms, in this order, where a model's catalog ID plays it alone, such as "
        "escalation,openai/gpt-6.1-terra",
    ),
    resume: Path | None = typer.Option(
        None, help="The folder of a run that stopped early, whose finished tasks count in this one"
    ),
    keep: str = typer.Option(
        "", help="Arms that count only what the resumed run finished and play nothing more"
    ),
    tasks: str = typer.Option("all", help=TASKS_HELP),
    captured: str | None = typer.Option(None, help=CAPTURED_HELP),
    since: str = typer.Option("14d", help=SINCE_HELP),
    sessions: int | None = typer.Option(None, help=SESSIONS_HELP),
    seed: int = typer.Option(0, help="The seed that draws the captured sessions"),
    max_usd: float = typer.Option(5.0, help="Most each arm may spend on paid models"),
    root: Path = typer.Option(Path("results")),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """E7, whether routing helps agents, over AgentLoop and captured sessions."""
    from switchyard.agentloop.tasks import load_tasks
    from switchyard.bench.agents import run_e7
    from switchyard.bench.finish import parse_check
    from switchyard.cli.agentloop_cmds import select
    from switchyard.cli.runtime import load_all, load_env

    load_env()
    cfg, catalog = load_all(config)
    chosen = [] if tasks == "none" else select(load_tasks(), tasks)
    replay = _captured(cfg, captured, since, sessions, seed)
    summary = asyncio.run(
        run_e7(
            cfg,
            catalog,
            chosen,
            root=root,
            frontier=frontier,
            local_medium=local_medium,
            cascade=cascade,
            max_usd=max_usd,
            captured=replay,
            cheap=cheap,
            escalate=escalate,
            escalation=_thresholds(escalation),
            base=base,
            finish=parse_check(finish) if finish else None,
            order=list(_names(arms)) if arms else None,
            resume=resume,
            keep=_names(keep),
        )
    )
    _done(summary, root)


@bench_app.command("caching")
def caching_cmd(
    model: str = typer.Option("switchyard/auto", help="A virtual model, or a model to pin"),
    tasks: str = typer.Option("all", help=TASKS_HELP),
    captured: str | None = typer.Option(None, help=CAPTURED_HELP),
    since: str = typer.Option("14d", help=SINCE_HELP),
    sessions: int | None = typer.Option(None, help=SESSIONS_HELP),
    seed: int = typer.Option(0, help="The seed that draws the captured sessions"),
    max_usd: float = typer.Option(5.0, help="Most each variant may spend on paid models"),
    root: Path = typer.Option(Path("results")),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """E6, what caching and stickiness save in agent sessions, over AgentLoop and captured sessions."""
    from switchyard.agentloop.tasks import load_tasks
    from switchyard.bench.agents import run_e6
    from switchyard.cli.agentloop_cmds import select
    from switchyard.cli.runtime import load_all, load_env

    load_env()
    cfg, catalog = load_all(config)
    chosen = [] if tasks == "none" else select(load_tasks(), tasks)
    replay = _captured(cfg, captured, since, sessions, seed)
    summary = asyncio.run(
        run_e6(cfg, catalog, chosen, root=root, model=model, max_usd=max_usd, captured=replay)
    )
    _done(summary, root)


def added_p50(path: Path, concurrency: int) -> dict[str, list[float]]:
    """What the gateway added at the median with each config, in every E1 run under a folder,
    or in the one run whose summary this is."""
    out: dict[str, list[float]] = {}
    for summary in [path] if path.is_file() else sorted(path.glob("**/summary.json")):
        for point in json.loads(summary.read_text())["metrics"]["points"]:
            if point["concurrency"] == concurrency and point.get("added_p50_ms"):
                ms = float(point["added_p50_ms"]["median"])
                out.setdefault(str(point["config"]), []).append(ms)
    return out


@bench_app.command("check")
def check(
    after: Path = typer.Argument(..., help="An E1 summary.json, or a folder of E1 runs"),
    before: Path = typer.Argument(..., help="The same of the version to compare with"),
    tolerance: float = typer.Option(0.20, help="Allowed growth of the added p50"),
    concurrency: int = typer.Option(16),
) -> None:
    """Fail when the gateway's added p50 at a concurrency grew past the tolerance, between two
    sets of E1 runs that one machine made in turns (scripts/overhead.sh)."""
    now, then = added_p50(after, concurrency), added_p50(before, concurrency)
    if not now or now.keys() != then.keys():
        typer.echo(f"{after} and {before} hold no runs of the same configs", err=True)
        raise typer.Exit(1)
    worse: list[str] = []
    for config in sorted(now):
        ms, was = statistics.median(now[config]), statistics.median(then[config])
        if ms > was * (1 + tolerance):
            worse.append(config)
        typer.echo(
            f"{config}: added p50 {ms:.2f} ms against {was:.2f}, which is {ms / was - 1:+.0%}, "
            f"over {len(now[config])} and {len(then[config])} runs "
            f"({_spread(now[config])} against {_spread(then[config])})"
        )
    if worse:
        typer.echo(f"overhead grew by more than {tolerance:.0%} for {', '.join(worse)}", err=True)
        raise typer.Exit(1)


def _spread(ms: list[float]) -> str:
    return f"{min(ms):.2f} to {max(ms):.2f}"


@bench_app.command("parity")
def parity_cmd(
    root: Path = typer.Option(Path("results"), help="Where the run folder goes"),
) -> None:
    """Check that a routed request reaches the upstream as its pinned twin does (M27)."""
    summary = asyncio.run(parity.run_parity(root))
    metrics = summary["metrics"]
    typer.echo(
        f"{metrics['identical']} of {metrics['requests']} requests in {metrics['cases']} cases "
        f"were the same routed and pinned"
    )
    _done(summary, root)
    if metrics["differing_cases"]:
        for note in summary["notes"][1:]:
            typer.echo(note, err=True)
        raise typer.Exit(1)


@bench_app.command("signs")
def signs_cmd(
    run: Path = typer.Argument(help="The folder of a finished run of E7"),
    arm: str = typer.Option("always_cheap", help="An arm whose sessions one model played alone"),
    root: Path = typer.Option(Path("results"), help="Where the run folder goes"),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Say whether the signs of trouble mark the sessions that failed (M28)."""
    from switchyard.bench.signs import run_signs
    from switchyard.cli.runtime import load_all

    cfg, _ = load_all(config)
    try:
        summary = run_signs(cfg, run, arm=arm, root=root)
    except ValueError as err:
        raise typer.BadParameter(str(err)) from None
    _done(summary, root)


@bench_app.command("finish")
def finish_cmd(
    run: Path = typer.Argument(help="The folder of a finished run of E7, results/e7/<run_id>"),
    checks: str = typer.Option(
        ..., help="The checks to compare, each as model:rubric or model:rubric:effort"
    ),
    arms: str = typer.Option("always_cheap", help="The arms that one cheap model played alone"),
    choose: str = typer.Option("hard:20:2001:5", help="The tasks to choose the check on"),
    confirm: str = typer.Option("hard:20:2021:5", help="The tasks to confirm the choice on"),
    passes: int = typer.Option(3, help="How often each check is asked about each session"),
    max_usd: float = typer.Option(1.0, help="The most the checks may spend"),
    root: Path = typer.Option(Path("results"), help="Where the run folder goes"),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Whether a finish check would catch the sessions a cheap model ended too early (M33)."""
    from switchyard.agentloop.tasks import load_tasks
    from switchyard.bench.finish import parse_check, run_finish
    from switchyard.cli.agentloop_cmds import select
    from switchyard.cli.runtime import load_all, load_env

    load_env()
    cfg, catalog = load_all(config)
    tasks = load_tasks()
    try:
        summary = asyncio.run(
            run_finish(
                cfg,
                catalog,
                run,
                arms=_names(arms),
                checks=[parse_check(c) for c in _names(checks)],
                choose={t.id for t in select(tasks, choose)},
                confirm={t.id for t in select(tasks, confirm)},
                passes=passes,
                max_usd=max_usd,
                env=dict(os.environ),
                root=root,
            )
        )
    except (FileNotFoundError, ValueError) as err:
        raise typer.BadParameter(str(err)) from None
    _done(summary, root)


@bench_app.command("teach")
def teach_cmd(
    run: Path = typer.Argument(help="The folder of a finished run of E7, results/e7/<run_id>"),
    arms: str = typer.Option(
        ..., help="The arms whose sessions the router learns from, separated by commas"
    ),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Label a run's sessions with how their tasks ended, which moves the routing of every app
    on the ledger that the config names, so an experiment does it on a copy (M32)."""
    from switchyard.bench.teach import teach
    from switchyard.cli.runtime import load_all, load_env

    load_env()
    cfg, catalog = load_all(config)
    try:
        taught = asyncio.run(teach(cfg, catalog, run, _names(arms)))
    except (FileNotFoundError, ValueError) as err:
        raise typer.BadParameter(str(err)) from None
    for arm in taught:
        typer.echo(
            f"{arm['arm']}: {arm['solved']} of {arm['sessions']} sessions solved, "
            f"{arm['requests']} requests of {', '.join(arm['models'])} labelled in "
            f"{arm['families']} prompt families"
        )


@bench_app.command("labels")
def labels_cmd(
    results: Path = typer.Option(
        Path("docs/results/agentloop"), help="The folder of AgentLoop results to learn from"
    ),
    models: str = typer.Option(
        "anthropic/claude-haiku-5-5,openai/gpt-6-luna,anthropic/claude-sonnet-5-5",
        help="Models that each played every one of the tasks alone, separated by commas",
    ),
    known: str = typer.Option("variants:40:1", help="The tasks of the roles the router knows"),
    new: str = typer.Option("hard:20:2001:5", help="The tasks of one new and harder role"),
    draws: int = typer.Option(300, help="Random draws for each setting"),
    root: Path = typer.Option(Path("results"), help="Where the run folder goes"),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Compare how much evidence the router needs before it trusts a role's own record (M32)."""
    from switchyard.agentloop.tasks import load_tasks
    from switchyard.bench.labels import run_labels
    from switchyard.cli.agentloop_cmds import select
    from switchyard.cli.runtime import load_all

    _, catalog = load_all(config)
    written = load_tasks()
    try:
        summary = run_labels(
            catalog,
            results,
            [m.strip() for m in models.split(",") if m.strip()],
            select(written, known),
            select(written, new),
            draws=draws,
            root=root,
        )
    except ValueError as err:
        raise typer.BadParameter(str(err)) from None
    _done(summary, root)


@bench_app.command("latency")
def latency_cmd(
    ledgers: list[Path] = typer.Argument(
        ..., help="The ledger files whose finished calls to read, which may overlap"
    ),
    root: Path = typer.Option(Path("results"), help="Where the run folder goes"),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Say how far off the estimate of a hosted call's time is, before and after it is learned (M37)."""
    from switchyard.bench.latency import run_latency
    from switchyard.cli.runtime import load_all

    _, catalog = load_all(config)
    try:
        summary = run_latency(ledgers, catalog, root=root)
    except ValueError as err:
        raise typer.BadParameter(str(err)) from None
    _done(summary, root)


@bench_app.command("cold-start")
def cold_start_cmd(
    results: Path = typer.Option(
        Path("docs/results"), help="The folder of published results to learn the records from"
    ),
    tasks: str = typer.Option(
        "variants:200:1+hard:100:2001:5", help="The tasks whose roles a session can have"
    ),
    draws: int = typer.Option(200, help="How many new installs to play under each rule"),
    workers: int = typer.Option(0, help="Processes to use, or 0 for two fewer than the cores"),
    root: Path = typer.Option(Path("results"), help="Where the run folder goes"),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Replay what an install learns from its own traffic (M35, M39, M40, M43)."""
    from switchyard.agentloop.tasks import load_tasks
    from switchyard.bench.cold_start import run_cold_start
    from switchyard.cli.agentloop_cmds import select
    from switchyard.cli.runtime import load_all

    _, catalog = load_all(config)
    try:
        summary = run_cold_start(
            catalog,
            results,
            select(load_tasks(), tasks),
            draws=draws,
            workers=workers or None,
            root=root,
        )
    except ValueError as err:
        raise typer.BadParameter(str(err)) from None
    _done(summary, root)


@bench_app.command("new-install")
def new_install_cmd(
    tasks: str = typer.Option("variants:200:30+hard:100:2301:5", help=TASKS_HELP),
    single: str = typer.Option("openai/gpt-6.1-terra", help="The model that plays them all alone"),
    order: int = typer.Option(35, help="The seed that shuffles the tasks, the same for both"),
    block: int = typer.Option(50, help="Sessions in each point of the learning curve"),
    max_usd: float = typer.Option(5.0, help="Most each of the two may spend on paid models"),
    resume: Path | None = typer.Option(
        None, help="The folder of a run that stopped early, to carry on with what it had learned"
    ),
    beside: Path | None = typer.Option(
        None, help="The folder of a run whose results of the single model stand in for playing it"
    ),
    root: Path = typer.Option(Path("results")),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Play a new install live from an empty ledger, beside one model alone (M35)."""
    from switchyard.agentloop.tasks import load_tasks
    from switchyard.bench.new_install import run_new_install
    from switchyard.cli.agentloop_cmds import select
    from switchyard.cli.runtime import load_all, load_env

    load_env()
    cfg, catalog = load_all(config)
    try:
        summary = asyncio.run(
            run_new_install(
                cfg,
                catalog,
                select(load_tasks(), tasks),
                single=single,
                seed=order,
                block=block,
                max_usd=max_usd,
                root=root,
                resume=resume,
                beside=beside,
            )
        )
    except ValueError as err:
        raise typer.BadParameter(str(err)) from None
    _done(summary, root)


@bench_app.command("tau-bench")
def tau_bench_cmd(
    part: str = typer.Argument(
        ..., help="learn, which teaches the router, test, or default, which is a new install"
    ),
    clone: Path = typer.Option(Path("var/tau2/repo"), help="The benchmark's own clone"),
    each: int = typer.Option(25, help="Tasks of each domain, which is 25 for a whole half"),
    parallel: int = typer.Option(6, help="Conversations an arm holds at the same time"),
    max_usd: float = typer.Option(5.0, help="Most the whole run may spend on paid models"),
    max_steps: int | None = typer.Option(
        None, help="End each conversation after this many steps, which is for rehearsals"
    ),
    learned: Path | None = typer.Option(
        None, help="The folder of the run that taught the router, which the test needs"
    ),
    beside: list[Path] = typer.Option(
        [], help="The folders of the runs whose results of Terra stand beside the default config"
    ),
    resume: Path | None = typer.Option(
        None, help="The folder of a run of the same part, whose finished tasks count in this one"
    ),
    root: Path = typer.Option(Path("results")),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Play tau-bench's tasks on single models and on the router, or on a new install (M36)."""
    from switchyard.bench.tau_bench import run_tau_bench
    from switchyard.cli.runtime import load_all, load_env

    if part not in ("learn", "test", "default"):
        raise typer.BadParameter(f"{part} is not learn, test or default")
    load_env()
    cfg, catalog = load_all(config)
    try:
        summary = asyncio.run(
            run_tau_bench(
                cfg,
                catalog,
                clone,
                part,
                each=each,
                parallel=parallel,
                max_usd=max_usd,
                max_steps=max_steps,
                learned=learned,
                saved=beside,
                resume=resume,
                root=root,
            )
        )
    except ValueError as err:
        raise typer.BadParameter(str(err)) from None
    _done(summary, root)


@bench_app.command("profile")
def profile(
    label: str = typer.Option(..., help="The profile's name, such as before or after"),
    seconds: float = typer.Option(15.0, "--seconds", help="Seconds of load"),
    concurrency: int = typer.Option(64, help="Requests in flight"),
    out: Path = typer.Option(profiling.OUT, help="Where the summary goes, as <label>.json"),
    root: Path = typer.Option(Path("results"), help="Where the profile itself goes"),
) -> None:
    """Profile a routed gateway under E1's load with pyinstrument, which runs through uv."""
    try:
        import pyinstrument  # noqa: F401  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        typer.echo(
            "pyinstrument is not a dependency, so run this through uv, as in "
            "`uv run --with pyinstrument switchyard bench profile --label now`",
            err=True,
        )
        raise typer.Exit(2) from exc
    settings = profiling.ProfileSettings(label, seconds, concurrency, out=out)
    folder = root / "e1-profile" / f"{label}-{new_run_id()}"
    try:
        summary = profiling.profile_gateway(settings, folder)
    except RuntimeError as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(2) from exc
    typer.echo(f"profile {label}: {summary['requests_per_s']:.0f} requests a second under the")
    typer.echo(f"profiler, written to {out / (label + '.json')} and {folder / 'profile.txt'}")
    for name, share in summary["packages"].items():
        typer.echo(f"  {share:6.1%}  {name}")


@bench_app.command("specialist")
def specialist_cmd(
    profile: str = typer.Option("gpu-24g", help="The deploy profile whose specialist to train"),
    samples: int = typer.Option(4, help="Answers sampled for each training item"),
    temperature: float = typer.Option(0.8, help="The temperature of those answers"),
    holdout: float = typer.Option(0.3, help="The share of the family's items held out"),
    items: int | None = typer.Option(None, help="Use only this many of the family's items"),
    rank: int = typer.Option(16, help="The LoRA adapter's rank"),
    epochs: float = typer.Option(2.0, help="Passes over the verified answers"),
    usd_per_hour: float | None = typer.Option(None, help="What the GPU costs an hour"),
    register: bool = typer.Option(True, "--register/--no-register", help="Add it to the catalog"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Run every step against the fakes"),
    root: Path = typer.Option(Path("results")),
) -> None:
    """The specialist of M17, a LoRA adapter trained on the local model's verified answers to
    one family of prompts, served by vLLM beside its base and compared with it (M29)."""
    from switchyard.bench import specialist

    kwargs = {
        "profile": profile,
        "samples": samples,
        "temperature": temperature,
        "holdout": holdout,
        "items": items,
        "rank": rank,
        "epochs": epochs,
        "usd_per_hour": usd_per_hour,
        "register": register,
        "root": root,
    }
    # A dry run keeps its own short item count unless one is given, and registers nothing.
    chosen = {k: v for k, v in kwargs.items() if not (k == "items" and v is None)}
    settings = (
        specialist.SpecialistSettings.dry(**{k: v for k, v in chosen.items() if k != "register"})
        if dry_run
        else specialist.SpecialistSettings(**chosen)
    )
    try:
        summary = asyncio.run(specialist.run_specialist(settings))
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(2) from exc
    _done(summary, root)


@bench_app.command("gpu-all")
def gpu_all_cmd(
    profile: str = typer.Option("gpu-24g", help="The deploy profile of the machine's GPU"),
    role: str | None = typer.Option(None, help="The profile's server to measure"),
    usd_per_hour: float = typer.Option(1.20, help="What the GPU costs an hour"),
    hosted_model: str = typer.Option("gpt-oss-20b, hosted", help="E9's hosted equivalent"),
    input_per_mtok: float = typer.Option(0.05, help="Its price per million input tokens"),
    output_per_mtok: float = typer.Option(0.20, help="Its price per million output tokens"),
    forms: Path = typer.Option(quantization.FORMS, help="E3's forms file"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Run every step against the fakes"),
    setup: bool = typer.Option(True, "--setup/--no-setup", help="Install vLLM and llama.cpp"),
    root: Path = typer.Option(Path("results")),
) -> None:
    """The GPU run in one command, which sets up vLLM and llama.cpp, runs E2, E3, E4, E9 and the
    specialist, publishes them and regenerates the docs, as docs/gpu-runbook.md describes."""
    settings = gpu_all.GpuSettings(
        profile=profile,
        role=role,
        usd_per_hour=usd_per_hour,
        hosted_model=hosted_model,
        input_per_mtok=input_per_mtok,
        output_per_mtok=output_per_mtok,
        forms=forms,
        dry_run=dry_run,
        setup=setup,
        root=root,
    )

    def say(step: gpu_all.StepResult) -> None:
        where = f" in {step.folder}" if step.folder else ""
        why = f", {step.detail}" if step.detail else ""
        typer.echo(f"{step.name}: {step.status} after {step.seconds:.0f} s{where}{why}")

    results = gpu_all.Pipeline(settings, say=say).go()
    typer.echo(f"steps written to {gpu_all.write_steps(results, root)}")
    if any(step.status == "failed" for step in results):
        raise typer.Exit(1)


@report_app.command("publish")
def publish_cmd(
    run: Path = typer.Argument(..., help="The run folder, results/<experiment>/<run_id>"),
    name: str | None = typer.Option(
        None, "--as", help="Publish to docs/results/<name>/, beside the experiment's own run"
    ),
) -> None:
    """Copy a finished run's summary, manifest, report and plots to docs/results/<experiment>/."""
    try:
        copied = publish.publish(run, name=name)
    except publish.PublishRefused as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(2) from exc
    for path in copied:
        typer.echo(str(path))


@report_app.command("docs")
def docs_cmd(
    check_only: bool = typer.Option(False, "--check"),
    root: Path = typer.Option(Path("."), help="The checkout whose docs to render"),
) -> None:
    """Render the docs whose numbers come from docs/results, from docs/templates."""
    from switchyard.bench import docgen
    from switchyard.bench.facts import DocError

    try:
        stale = docgen.render_all(root, check=check_only)
    except DocError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    if check_only and stale:
        typer.echo("differ from their templates: " + ", ".join(map(str, stale)), err=True)
        raise typer.Exit(1)
    typer.echo("rendered " + (", ".join(map(str, stale)) if stale else "nothing, all current"))


@report_app.command("readme")
def readme_cmd(
    check_only: bool = typer.Option(False, "--check"),
    root: Path = typer.Option(Path("."), help="The checkout whose docs to render"),
) -> None:
    """Another name for `report docs`, which renders the README among the generated docs."""
    docs_cmd(check_only, root)


@report_app.command("reproduce")
def reproduce_cmd(
    only: str = typer.Option("", help="Only these experiments, such as e8,e2"),
) -> None:
    """Run every published experiment again where this machine can, and say whether each agrees."""
    from switchyard.bench.reproduce import reproduce

    outcomes = reproduce(list(_names(only)) or None)
    for o in outcomes:
        verdict = {True: "agrees", False: "DIFFERS", None: "skipped"}[o.agrees]
        typer.echo(f"{o.experiment:10} {o.published:10} -> {o.status:10} {verdict:8} {o.detail}")
    if any(o.agrees is False for o in outcomes):
        raise typer.Exit(1)
