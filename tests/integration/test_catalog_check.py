"""`switchyard catalog check` on the fakes, end to end (design section 8.2, ADR 0048)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
import yaml
from typer.testing import CliRunner

from support.gateway import fake_config_dict
from switchyard.cli.catalog_cmds import entries_of
from switchyard.cli.main import app as cli
from switchyard.core.clock import ManualClock
from switchyard.core.config_load import parse_config
from switchyard.cost.catalog import load_catalog

TODAY = date(2026, 12, 20)
LAST_READ = TODAY - timedelta(days=10)


@pytest.fixture(autouse=True)
def one_day(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hold the command's clock on one day, because a run that began before midnight and ended
    after it once found an entry to be a day older than the test had made it."""
    clock = ManualClock(datetime(TODAY.year, TODAY.month, TODAY.day, 12, tzinfo=UTC))
    monkeypatch.setattr("switchyard.cli.catalog_cmds.SystemClock", lambda: clock)


def entry(model: str, as_of: date) -> dict[str, Any]:
    return {
        "model": model,
        "provider_family": "vendor",
        "as_of": as_of,
        "source": "synthetic" if model.startswith("fake/") else "https://example.test/pricing",
        "price": {"input_per_mtok": 1.0, "output_per_mtok": 5.0},
        "capabilities": {"context_window": 8192, "max_output_tokens": 1024, "tools": "parallel"},
    }


def check(
    tmp_path: Path,
    entries: list[dict[str, Any]],
    listed: dict[str, date | None],
    **changes: Any,
) -> tuple[int, list[str]]:
    """Run the command on a config whose hosted fake lists the given models."""
    catalog, profile, path = (tmp_path / n for n in ("catalog.yaml", "fake.yaml", "config.yaml"))
    catalog.write_text(yaml.safe_dump(entries))
    models = {name: {"created": day} if day else {} for name, day in listed.items()}
    profile.write_text(yaml.safe_dump({"models": models}))
    raw = fake_config_dict(tmp_path, profile=profile) | {"catalog": str(catalog)} | changes
    path.write_text(yaml.safe_dump(raw))
    done = CliRunner().invoke(cli, ["catalog", "check", "--config", str(path)])
    return done.exit_code, done.output.splitlines()


def test_a_catalog_that_names_every_current_model_passes(tmp_path: Path) -> None:
    entries = [entry("fake/small", LAST_READ), entry("fake/large", LAST_READ)]
    # The local fake lists the same models, but only what it has loaded, so it is not asked.
    listed = {"fake/small": LAST_READ, "fake/large": LAST_READ, "fake/large-20261201": LAST_READ}
    code, lines = check(tmp_path, entries, listed)
    assert code == 1  # fake/small is new to fake-api, which the config binds only fake/large to
    assert lines == [f"new: fake-api has fake/small, since {LAST_READ}"]
    del listed["fake/small"]
    code, lines = check(tmp_path, entries, listed | {"fake/medium": date(2026, 1, 2)})
    assert (code, lines) == (
        0,
        [
            "left out: 1 of the older models of fake-api, the newest of them fake/medium, "
            "since 2026-01-02",
            "the catalog is up to date with fake-api",
        ],
    )


def test_it_names_what_is_new_what_is_missing_and_what_is_old(tmp_path: Path) -> None:
    entries = [
        entry("fake/small", LAST_READ),
        entry("fake/large", LAST_READ),
        entry("vendor/m", TODAY - timedelta(days=31)),
    ]
    code, lines = check(tmp_path, entries, {"fake/next": TODAY, "fake/undated": None})
    assert code == 1
    assert lines == [
        "new: fake-api has fake/undated, though its list gives no day",
        f"new: fake-api has fake/next, since {TODAY}",
        "missing: fake-api no longer lists fake/large",
        "old: vendor/m was last read 31 days ago",
    ]


@respx.mock
def test_a_paid_provider_is_asked_while_spending_is_off_and_a_refusal_is_a_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A list is free, so no permission to spend is needed, and here there is none.
    monkeypatch.delenv("SWITCHYARD_ALLOW_PAID", raising=False)
    monkeypatch.setenv("VENDOR_KEY", "test-key-not-real")
    route = respx.get("https://api.vendor.test/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "m-2", "created": 1_798_000_000}]})
    )
    vendor = {
        "id": "vendor",
        "kind": "openai_compat",
        "base_url": "https://api.vendor.test/v1",
        "api_key": "${VENDOR_KEY}",
        "simulate_paid": True,
    }
    small = {"id": "fake-local", "kind": "fake", "local": True}
    small["profile_file"] = str(tmp_path / "fake.yaml")
    changes = {
        "providers": [small, vendor],
        "models": [{"id": "fake/small", "provider": "fake-local"}],
    }
    entries = [entry("fake/small", LAST_READ), entry("vendor/m-2", LAST_READ)]
    code, lines = check(tmp_path, entries, {"fake/small": None}, **changes)
    assert (code, lines) == (0, ["the catalog is up to date with vendor"])
    route.mock(return_value=httpx.Response(401, json={"error": {"message": "bad key"}}))
    code, lines = check(tmp_path, entries, {"fake/small": None}, **changes)
    assert code == 1
    assert len(lines) == 1
    assert lines[0].startswith("unread: the list of vendor, because ")
    assert "test-key-not-real" not in lines[0]


def test_a_bound_model_goes_by_its_upstream_name_and_an_unbound_one_by_its_id(
    tmp_path: Path,
) -> None:
    raw = fake_config_dict(tmp_path)
    raw["models"].append(
        {"id": "anthropic/claude-haiku-5-5", "provider": "fake-api", "upstream": "haiku"}
    )
    raw["providers"].append(
        {"id": "anthropic", "kind": "anthropic", "base_url": "http://127.0.0.1:1", "enabled": False}
    )
    config = parse_config(raw, env={})
    catalog = load_catalog(config.catalog)
    by_id = {p.id: p for p in config.providers}
    assert {n: e.model for n, e in entries_of(config, catalog, by_id["fake-api"]).items()} == {
        "fake/large": "fake/large",
        "haiku": "anthropic/claude-haiku-5-5",
    }
    claude = entries_of(config, catalog, by_id["anthropic"])
    assert claude["claude-haiku-5-5"].model == "anthropic/claude-haiku-5-5"
    assert claude["claude-fable-5-2"].model == "anthropic/claude-fable-5-2"
