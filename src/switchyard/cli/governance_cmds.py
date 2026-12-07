"""`switchyard approvals`, `switchyard policy`, `switchyard audit` and `switchyard budgets` (design section 11).

These work on the database directly, so they run whether or not a gateway
is up, and a running gateway picks up what they change, since it re-reads
policy stages every few seconds and checks approvals and leases in the
database when a request names them. Every change is written to the audit
log with `human:cli` as its actor.
"""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import typer
import yaml
from rich.console import Console
from rich.table import Table

from switchyard.cli.runtime import load_all
from switchyard.core.config import PolicyConfig, SwitchyardConfig
from switchyard.cost.money import nusd_to_usd, usd_to_nusd
from switchyard.execution.governance import Governance
from switchyard.governance.lifecycle import PromotionRefused
from switchyard.telemetry.ledger.db import sqlite_path
from switchyard.telemetry.ledger.migrate import migrate

ACTOR = "human:cli"
approvals_app = typer.Typer(help="Decide pending approvals.", no_args_is_help=True)
policy_app = typer.Typer(help="Move policy versions through their stages.", no_args_is_help=True)
audit_app = typer.Typer(help="Read and check the audit log.", no_args_is_help=True)
budgets_app = typer.Typer(help="Read and change budgets.", no_args_is_help=True)
console = Console()


def _governance(config: str | None) -> tuple[SwitchyardConfig, Governance]:
    cfg, _ = load_all(config)
    migrate(cfg.storage.db_url)
    gov = Governance(cfg, sqlite_path(cfg.storage.db_url))
    return cfg, gov


def _split(ref: str) -> tuple[str, str]:
    name, sep, version = ref.partition("@")
    if not sep or not version:
        raise typer.BadParameter("name a version as <policy>@<version>")
    return name, version


@approvals_app.command("list")
def approvals_list(
    state: str | None = typer.Option("pending", help="Only this state, or 'all'"),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """List approvals, the pending ones by default."""
    _, gov = _governance(config)
    table = Table(show_header=True)
    for column in ("id", "state", "rule", "app", "scope", "summary", "expires"):
        table.add_column(column)
    for a in gov.approvals.list(None if state == "all" else state):
        table.add_row(
            a.id, a.state, a.rule, a.app, a.scope, json.dumps(a.summary), a.expires_at[:19]
        )
    console.print(table)


def _decide(
    approval_id: str,
    approve: bool,
    note: str | None,
    standing: dict[str, Any] | None,
    config: str | None,
) -> None:
    _, gov = _governance(config)
    try:
        decided = gov.approvals.decide(
            approval_id, approve=approve, decider=ACTOR, note=note, standing=standing
        )
    except KeyError as exc:
        typer.echo(f"no approval {approval_id}", err=True)
        raise typer.Exit(2) from exc
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    typer.echo(
        f"{decided.id} is {decided.state}"
        + (f", standing until {decided.expires_at}" if standing else "")
    )


@approvals_app.command("approve")
def approve(
    approval_id: str,
    note: str | None = typer.Option(None),
    standing: bool = typer.Option(False, help="Let later matching requests through too"),
    app: str | None = typer.Option(None, help="A standing approval's app glob"),
    model_glob: str | None = typer.Option(None, help="A standing approval's model glob"),
    cap_per_request_usd: float | None = typer.Option(None),
    total_cap_usd: float | None = typer.Option(None),
    until: str | None = typer.Option(None, help="A standing approval's end, as an ISO time"),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Approve a pending approval, once or as a standing approval with caps."""
    scope: dict[str, Any] | None = None
    if standing:
        scope = {"app": app, "model_glob": model_glob, "until": until}
        if cap_per_request_usd is not None:
            scope["cap_per_request_nusd"] = usd_to_nusd(Decimal(repr(cap_per_request_usd)))
        if total_cap_usd is not None:
            scope["total_cap_nusd"] = usd_to_nusd(Decimal(repr(total_cap_usd)))
    _decide(approval_id, True, note, scope, config)


@approvals_app.command("deny")
def deny(
    approval_id: str,
    note: str | None = typer.Option(None),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Deny a pending approval."""
    _decide(approval_id, False, note, None, config)


@policy_app.command("list")
def policy_list(config: str | None = typer.Option(None, "--config")) -> None:
    """Every registered policy version and its stage."""
    _, gov = _governance(config)
    table = Table(show_header=True)
    for column in ("policy", "version", "stage", "author", "gate reports", "created"):
        table.add_column(column)
    for v in gov.registry.versions():
        table.add_row(
            v.name, v.version, v.stage, v.author, ", ".join(sorted(v.reports)), v.created_at[:19]
        )
    console.print(table)


@policy_app.command("register")
def policy_register(
    name: str, file: Path, config: str | None = typer.Option(None, "--config")
) -> None:
    """Register a policy config from a YAML or JSON file as a draft version."""
    _, gov = _governance(config)
    raw = yaml.safe_load(file.read_text())
    policy = PolicyConfig.model_validate(raw)
    version = gov.registry.register(name, policy.model_dump(by_alias=True, mode="json"), ACTOR)
    typer.echo(f"{name}@{version.version} is {version.stage}")


@policy_app.command("report")
def policy_report(
    ref: str,
    gate: str = typer.Option(..., help="offline, shadow or canary"),
    file: Path = typer.Option(..., help="The gate report as JSON"),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Attach a gate report to a version, which promotion checks."""
    _, gov = _governance(config)
    name, version = _split(ref)
    digest = gov.registry.add_report(name, version, gate, json.loads(file.read_text()), ACTOR)
    typer.echo(f"{gate} report for {ref} stored as {digest[:12]}")


def _stage(ref: str, action: str, config: str | None) -> None:
    cfg, gov = _governance(config)
    name, version = _split(ref)
    try:
        if action == "shadow":
            gov.registry.shadow(name, version, ACTOR)
        elif action == "canary":
            gov.registry.canary(name, version, ACTOR)
        else:
            manual = cfg.lifecycle.promotion == "manual"
            approver = promotion_approver(gov, name, version) if manual else None
            gov.registry.promote(name, version, ACTOR, manual=manual, approver=approver)
    except (PromotionRefused, KeyError) as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(2) from exc
    found = gov.registry.get(name, version)
    typer.echo(f"{ref} is {found.stage if found else 'unknown'}")


def promotion_approver(gov: Governance, name: str, version: str) -> str | None:
    """The human who approved promoting this version, asking for that approval when nobody has yet."""
    approval = gov.promotion_approval(name, version)
    if approval.state == "approved":
        return approval.decider
    typer.echo(
        f"promoting {name}@{version} needs approval {approval.id}, so approve it and promote again",
        err=True,
    )
    return None


@policy_app.command("shadow")
def policy_shadow(ref: str, config: str | None = typer.Option(None, "--config")) -> None:
    """Let a version decide alongside the live one without serving."""
    _stage(ref, "shadow", config)


@policy_app.command("canary")
def policy_canary(ref: str, config: str | None = typer.Option(None, "--config")) -> None:
    """Send the canary share of traffic to a version."""
    _stage(ref, "canary", config)


@policy_app.command("promote")
def policy_promote(ref: str, config: str | None = typer.Option(None, "--config")) -> None:
    """Make a version live, if every gate it needs has a passing report."""
    _stage(ref, "promote", config)


@policy_app.command("rollback")
def policy_rollback(name: str, config: str | None = typer.Option(None, "--config")) -> None:
    """Put the previous live version back at once."""
    _, gov = _governance(config)
    try:
        back = gov.registry.rollback(name, ACTOR)
    except PromotionRefused as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(2) from exc
    typer.echo(f"{name}@{back.version} is live again")


@policy_app.command("preview")
def policy_preview(
    ref: str,
    since: str = typer.Option("7d", help="How far back, such as 12h or 7d"),
    out: Path | None = typer.Option(None, help="Write the report as JSON here"),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Replay logged requests with a version and report what it would change."""
    from switchyard.execution.preview import preview

    cfg, catalog = load_all(config)
    name, version = _split(ref)
    unit = since[-1]
    seconds = float(since[:-1]) * {"h": 3600, "d": 86_400, "m": 60}.get(unit, 1)
    report = asyncio.run(preview(cfg, catalog, name, version, seconds))
    if out is not None:
        out.write_text(json.dumps(report, indent=2, sort_keys=True))
    console.print_json(json.dumps({k: v for k, v in report.items() if k != "examples"}))
    for example in report["examples"][:20]:
        typer.echo(f"{example['request_id']}: {example['live']} -> {example['candidate']}")


@audit_app.command("verify")
def audit_verify(config: str | None = typer.Option(None, "--config")) -> None:
    """Recompute the hash chain and name the first broken sequence number."""
    _, gov = _governance(config)
    broken = gov.audit.verify()
    seq, digest = gov.audit.head()
    if broken is None:
        typer.echo(f"the chain of {seq} rows is intact, head {digest[:16]}")
        return
    typer.echo(f"the chain breaks at sequence {broken}", err=True)
    raise typer.Exit(1)


@audit_app.command("anchor")
def audit_anchor(
    path: Path = typer.Option(Path("var/audit_anchor.txt")),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Append today's head hash to the anchor file outside the database."""
    _, gov = _governance(config)
    typer.echo(gov.audit.anchor(path))


@audit_app.command("show")
def audit_show(
    limit: int = typer.Option(20), config: str | None = typer.Option(None, "--config")
) -> None:
    """The newest rows of the audit log."""
    _, gov = _governance(config)
    for row in gov.audit.rows(limit):
        typer.echo(
            f"{row['seq']} {row['at'][:19]} {row['actor']} {row['action']} {row['object']} {row['details_json']}"
        )


@budgets_app.command("list")
def budgets_list(config: str | None = typer.Option(None, "--config")) -> None:
    """Each budget's limit, spend and reservations in its current period, which it only reads."""
    _, gov = _governance(config)
    # A running gateway may still have the open reservations in flight, so they stay open.
    gov.book.recover(settle_open=False)
    table = Table(show_header=True)
    for column in ("budget", "scope", "period", "limit", "spent", "reserved"):
        table.add_column(column)
    for budget_id in sorted(gov.book.accounts):
        s = gov.book.status(budget_id)
        table.add_row(
            budget_id,
            str(s["scope"]),
            str(s["period"]),
            f"${nusd_to_usd(int(str(s['limit_nusd'])))}",
            f"${nusd_to_usd(int(str(s['spent_nusd'])))}",
            f"${nusd_to_usd(int(str(s['reserved_nusd'])))}",
        )
    console.print(table)


@budgets_app.command("set")
def budgets_set(
    budget_id: str,
    limit_usd: float = typer.Option(...),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Change a budget's limit, which a running gateway takes at its next start."""
    _, gov = _governance(config)
    if budget_id not in gov.book.accounts:
        typer.echo(f"no budget {budget_id}", err=True)
        raise typer.Exit(2)
    before = gov.book.accounts[budget_id].budget.limit_nusd
    limit = usd_to_nusd(Decimal(repr(limit_usd)))
    gov.book.set_limit(budget_id, limit, ACTOR)
    gov.audit.append(ACTOR, "budget.limit", budget_id, {"from_nusd": before, "to_nusd": limit})
    typer.echo(f"{budget_id} now has a limit of ${limit_usd}")
