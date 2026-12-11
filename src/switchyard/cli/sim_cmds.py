"""`switchyard sim`, which runs simulator scenarios and experiment E8 in simulation (M13)."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from switchyard.sim.bandit import compare
from switchyard.sim.e8 import run_e8
from switchyard.sim.simulator import Simulation, load_scenario

sim_app = typer.Typer(help="Simulate routing under load.", no_args_is_help=True)


@sim_app.command("run")
def run(
    scenario: Path = typer.Argument(
        ..., help="A scenario YAML file, such as scenarios/pacing-day.yaml"
    ),
    out: Path | None = typer.Option(None, help="Write the summary as JSON here"),
) -> None:
    """Run one scenario and print its summary."""
    summary = Simulation(load_scenario(scenario)).run()
    text = json.dumps(summary, indent=2, sort_keys=True)
    if out is not None:
        out.write_text(text + "\n")
    typer.echo(text)


@sim_app.command("e8")
def e8(
    scenario: Path = typer.Argument(Path("scenarios/e8.yaml"), help="The base scenario"),
    duration_s: float | None = typer.Option(
        None, "--duration-s", help="Simulated seconds per point"
    ),
    root: Path = typer.Option(Path("results")),
) -> None:
    """Experiment E8 in simulation, every spillover policy at half to twice the local capacity."""
    base = load_scenario(scenario)
    if duration_s is not None:
        base = base.model_copy(update={"duration_s": duration_s})
    summary = run_e8(base, root)
    typer.echo(
        f"e8 run {summary['run_id']} is {summary['status']}, in {root / 'e8' / summary['run_id']}"
    )


@sim_app.command("bandit")
def bandit_cmd(
    seeds: int = typer.Option(3, help="Synthetic worlds to compare on"),
    requests: int = typer.Option(50_000, help="Requests in each world"),
    epsilon: float = typer.Option(0.05, help="Epsilon of the epsilon-greedy baseline"),
) -> None:
    """Compare the lin_ts bandit with epsilon-greedy and print each one's regret."""
    typer.echo(json.dumps(compare(seeds, requests, epsilon), indent=2))


@sim_app.command("offpolicy")
def offpolicy_cmd(
    seeds: int = typer.Option(200, help="Synthetic worlds whose true policy value is known"),
    out: Path | None = typer.Option(None, help="Also write the summary to this file"),
) -> None:
    """How often each off-policy estimator's interval covers the known truth."""
    from switchyard.bench.runs import git_state
    from switchyard.sim.offpolicy import coverage

    summary = coverage(seeds)
    summary["git_sha"] = str(git_state().get("sha") or "")[:7]
    summary["command"] = f"switchyard sim offpolicy --seeds {seeds}"
    text = json.dumps(summary, indent=2, sort_keys=True)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")
    typer.echo(text)
