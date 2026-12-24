"""The `switchyard` command, which gathers every command group in one Typer app."""

from __future__ import annotations

import platform
from importlib import metadata

import typer
from rich.console import Console
from rich.table import Table

import switchyard

app = typer.Typer(
    name="switchyard",
    help="A self-hosted LLM gateway that routes each request to the cheapest good model.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


@app.callback()
def _root() -> None:
    """Switchyard's command line, one command group per area of the gateway."""


_KEY_PACKAGES = (
    "fastapi",
    "uvicorn",
    "httpx",
    "pydantic",
    "sqlalchemy",
    "numpy",
    "scikit-learn",
    "fastembed",
    "tokenizers",
    "tiktoken",
    "openai",
    "anthropic",
)


def _version_of(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


@app.command()
def version() -> None:
    """Print the versions of Switchyard, Python and the key dependencies."""
    table = Table(title=f"switchyard {switchyard.__version__}", show_header=True)
    table.add_column("package")
    table.add_column("version")
    table.add_row("python", platform.python_version())
    for package in _KEY_PACKAGES:
        table.add_row(package, _version_of(package))
    console.print(table)


from switchyard.cli import (  # noqa: E402
    admin_cmds,
    agentloop_cmds,
    bench_cmds,
    catalog_cmds,
    dataset_cmds,
    eval_cmds,
    explain_cmd,
    fleet_cmds,
    governance_cmds,
    label_cmds,
    ledger_cmds,
    router_cmds,
    server_cmds,
    sim_cmds,
)

app.command("serve")(server_cmds.serve)
app.command("fake-backend")(server_cmds.fake_backend)
app.command("explain")(explain_cmd.explain)
app.add_typer(admin_cmds.keys_app, name="keys")
app.add_typer(admin_cmds.db_app, name="db")
app.add_typer(admin_cmds.config_app, name="config")
app.add_typer(catalog_cmds.catalog_app, name="catalog")
app.add_typer(eval_cmds.eval_app, name="eval")
app.add_typer(router_cmds.router_app, name="router")
app.add_typer(fleet_cmds.fleet_app, name="fleet")
app.add_typer(bench_cmds.bench_app, name="bench")
app.add_typer(bench_cmds.report_app, name="report")
app.add_typer(governance_cmds.approvals_app, name="approvals")
app.add_typer(governance_cmds.policy_app, name="policy")
app.add_typer(governance_cmds.audit_app, name="audit")
app.add_typer(governance_cmds.budgets_app, name="budgets")
app.add_typer(sim_cmds.sim_app, name="sim")
app.add_typer(ledger_cmds.ledger_app, name="ledger")
app.add_typer(agentloop_cmds.agentloop_app, name="agentloop")
app.add_typer(dataset_cmds.dataset_app, name="dataset")
app.add_typer(label_cmds.label_app, name="label")


def main() -> None:  # pragma: no cover - console entry
    app()


if __name__ == "__main__":  # pragma: no cover - lets scripts run `python -m switchyard.cli.main`
    main()
