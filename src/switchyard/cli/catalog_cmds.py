"""`switchyard catalog`, which says where the model catalog has fallen behind."""

from __future__ import annotations

import asyncio

import typer

from switchyard.cli.runtime import load_all
from switchyard.core.clock import SystemClock
from switchyard.core.config import ProviderConfig, SwitchyardConfig
from switchyard.core.errors import UpstreamError
from switchyard.cost.catalog import Catalog, CatalogEntry
from switchyard.cost.freshness import ListFindings, compare, old_entries
from switchyard.execution.gateway import Gateway

catalog_app = typer.Typer(help="Look after the model catalog.", no_args_is_help=True)


def entries_of(
    config: SwitchyardConfig, catalog: Catalog, provider: ProviderConfig
) -> dict[str, CatalogEntry]:
    """The catalog's entries for a provider, by the names that the provider knows them by.

    They are the entries that the config binds to it, and those whose IDs start with its own,
    such as openai/gpt-6-luna, which nothing has to bind for the provider to list them."""
    named = {
        entry.model.removeprefix(f"{provider.id}/"): entry
        for entry in catalog.entries.values()
        if entry.model.startswith(f"{provider.id}/")
    }
    for binding in config.models:
        entry = catalog.get(binding.id)
        if binding.provider == provider.id and entry is not None:
            named = {name: e for name, e in named.items() if e.model != binding.id}
            named[binding.upstream or binding.id] = entry
    return named


async def read_lists(
    config: SwitchyardConfig, catalog: Catalog
) -> dict[str, ListFindings | UpstreamError]:
    """What each hosted provider's own list says beside our entries, or why it could not be read.

    Reading a list is free, so a paid provider is asked even while spending is not allowed,
    while a local server only lists what it has loaded and is left out."""
    gateway = Gateway(config, catalog)
    found: dict[str, ListFindings | UpstreamError] = {}
    for provider in config.providers:
        entries = entries_of(config, catalog, provider)
        if not provider.enabled or provider.local or not entries:
            continue
        if provider.id not in gateway.adapters:
            gateway.adapters[provider.id] = gateway.build_adapter(provider)
        try:
            found[provider.id] = compare(entries, await gateway.adapters[provider.id].models())
        except UpstreamError as exc:
            found[provider.id] = exc
    for adapter in gateway.adapters.values():
        await adapter.aclose()
    await gateway.db.dispose()
    gateway.governance.close()
    return found


def report(found: dict[str, ListFindings | UpstreamError], old: dict[str, int]) -> list[str]:
    """One line for each thing that needs a look."""
    lines: list[str] = []
    for provider, findings in found.items():
        if isinstance(findings, UpstreamError):
            lines.append(f"unread: the list of {provider}, because {findings.message}")
            continue
        for name, day in findings.new.items():
            since = f"since {day}" if day else "though its list gives no day"
            lines.append(f"new: {provider} has {name}, {since}")
        lines += [f"missing: {provider} no longer lists {model}" for model in findings.missing]
    return lines + [f"old: {model} was last read {days} days ago" for model, days in old.items()]


@catalog_app.command("check")
def catalog_check(config: str | None = typer.Option(None, "--config")) -> None:
    """Compare the catalog with each hosted provider's own list of models, which is a free call.

    Says which models are new, which ones a provider no longer lists and which entries were last
    read over 30 days ago, and exits with 1 when there is any of them."""
    cfg, catalog = load_all(config)
    found = asyncio.run(read_lists(cfg, catalog))
    lines = report(found, old_entries(catalog, SystemClock().now().date()))
    for line in lines:
        typer.echo(line)
    for provider, findings in found.items():
        if isinstance(findings, ListFindings) and findings.older:
            name, day = next(iter(findings.older.items()))
            typer.echo(
                f"left out: {len(findings.older)} of the older models of {provider}, "
                f"the newest of them {name}, since {day}"
            )
    asked = ", ".join(found) or "no provider"
    if lines:
        raise typer.Exit(1)
    typer.echo(f"the catalog is up to date with {asked}")
