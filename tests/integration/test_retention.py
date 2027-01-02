"""Retention, export and the daily summary (acceptance checks of M14, design section 13.7)."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pyarrow.dataset as ds
import yaml
from typer.testing import CliRunner

from support.gateway import GatewayHarness, fake_config_dict, gateway_harness
from switchyard.cli.main import app as cli
from switchyard.core.clock import utc_iso
from switchyard.execution.nightly import anomalies, facts, render, run_nightly, seconds_until
from switchyard.governance.approvals import signature
from switchyard.telemetry.ledger.export import export
from switchyard.telemetry.ledger.retention import auto_vacuum, prune, vacuum

ASK = {"model": "fake/small", "messages": [{"role": "user", "content": "Name a colour."}]}


def ledger(h: GatewayHarness) -> Path:
    return Path(str(h.gateway.config.storage.db_url).split("///", 1)[1])


async def send(h: GatewayHarness, n: int = 1, app: str | None = None) -> list[str]:
    ids: list[str] = []
    for i in range(n):
        headers = {"x-switchyard-app": app} if app else {}
        body = {**ASK, "messages": [{"role": "user", "content": f"Name colour {i}."}]}
        r = await h.client.post("/v1/chat/completions", json=body, headers=headers)
        assert r.status_code == 200, r.text
        ids.append(r.headers["x-switchyard-request-id"])
    await h.gateway.ledger.flush()
    return ids


def age(path: Path, request_id: str, days: float) -> None:
    """Move a request and its stored content back in time."""
    when = utc_iso(datetime.now(UTC) - timedelta(days=days))
    conn = sqlite3.connect(path)
    with conn:
        conn.execute("UPDATE requests SET received_at = ? WHERE id = ?", (when, request_id))
        conn.execute("UPDATE payloads SET created_at = ? WHERE request_id = ?", (when, request_id))
    conn.close()


def count(path: Path, table: str, request_id: str) -> int:
    conn = sqlite3.connect(path)
    column = "id" if table == "requests" else "request_id"
    try:
        return int(
            conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE {column} = ?",
                (request_id,),
            ).fetchone()[0]
        )
    finally:
        conn.close()


async def test_a_new_ledger_gives_freed_pages_back_without_a_rewrite(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        assert auto_vacuum(ledger(h)) == 2


async def test_pruning_deletes_old_requests_with_every_row_they_own(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        old, recent = await send(h, 2)
        path = ledger(h)
        age(path, old, 200)
        pruned = prune(path, h.gateway.config, datetime.now(UTC))
        assert pruned.requests == 1
        for table in ("requests", "attempts", "decisions", "payloads"):
            assert count(path, table, old) == 0, table
        assert count(path, "requests", recent) == 1
        assert count(path, "attempts", recent) == 1
        assert vacuum(path) >= 0


async def test_content_follows_each_apps_retention_and_zero_keeps_none(tmp_path: Path) -> None:
    overrides = {
        "apps": {"short": {"payload_retention_days": 7}, "never": {"payload_retention_days": 0}}
    }
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        [kept] = await send(h)
        [short] = await send(h, app="short")
        [never] = await send(h, app="never")
        path = ledger(h)
        assert count(path, "payloads", never) == 0
        age(path, kept, 10)
        age(path, short, 10)
        pruned = prune(path, h.gateway.config, datetime.now(UTC))
        assert pruned.payloads == 1
        assert count(path, "payloads", short) == 0
        assert count(path, "payloads", kept) == 1
        assert count(path, "requests", short) == 1


async def test_export_writes_one_folder_per_day_and_replaces_a_day_it_writes_again(
    tmp_path: Path,
) -> None:
    async with gateway_harness(tmp_path) as h:
        old, *_ = await send(h, 3)
        path = ledger(h)
        age(path, old, 1)
        today = datetime.now(UTC).date()
        out = tmp_path / "exports"
        for _ in range(2):
            counts = export(path, out, today - timedelta(days=1), today + timedelta(days=1))
            assert counts["requests"] == 3
        rows = ds.dataset(out / "requests", format="parquet", partitioning="hive").to_table()
        assert rows.num_rows == 3
        days = sorted(p.name for p in (out / "requests").iterdir())
        assert days == [f"date={today - timedelta(days=1)}", f"date={today}"]
        attempts = ds.dataset(out / "attempts", format="parquet", partitioning="hive").to_table()
        assert attempts.num_rows == 3
        assert not (out / "payloads").exists()


def test_anomalies_name_spikes_failures_budgets_roles_and_a_broken_audit_chain() -> None:
    calm: dict[str, Any] = {
        "cost_nusd": 10,
        "previous_spend": [10, 10, 10],
        "requests": 100,
        "errors": 1,
        "budgets_at_limit": [],
        "roles_left": [],
        "new_roles": {},
        "audit_broken_at": None,
    }
    assert anomalies(calm) == []
    loud = {
        **calm,
        "cost_nusd": 50,
        "errors": 20,
        "budgets_at_limit": ["daily"],
        "roles_left": [
            {
                "app": "lha",
                "task": "tool_step",
                "prompt_family": None,
                "model": "fake/small",
                "solved": 22.75,
                "sessions": 29.5,
                "now": "fake/large",
            }
        ],
        "new_roles": {"trading": 31},
        "audit_broken_at": 7,
    }
    found = anomalies(loud)
    assert any("5.0 times" in a for a in found)
    assert any("20.0% of requests failed" in a for a in found)
    assert any("daily" in a for a in found)
    assert any("row 7" in a for a in found)
    assert any("fake/small solved only 22.8 of its last 29.5 labelled" in a for a in found)
    assert any("31 of the last 50 sessions of the app trading had a role never" in a for a in found)


async def test_the_summary_reports_the_day_and_the_audit_head(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        await send(h, 2)
        h.gateway.governance.audit_append("human:test", "test.event", "x", {})
        today = datetime.now(UTC).date()
        text = render(await facts(h.gateway, today))
        seq, digest = h.gateway.governance.audit.head()
        assert f"Daily summary for {today}" in text
        assert "answered 2 requests" in text
        assert "| default | 2 |" in text
        assert f"`{seq} {digest}`" in text
        assert "Nothing looked wrong." in text


async def test_the_nightly_job_writes_the_report_and_posts_it_signed(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []

    def hook(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    overrides = {
        "storage": {
            "nightly": {"post_summary": True},
        },
        "approvals": {
            # A made-up value for the signature check, not a real secret.
            "notify": {
                "webhook_url": "http://hooks.test/daily",
                "hmac_secret": "test-secret",  # pragma: allowlist secret
            }
        },
    }
    async with gateway_harness(tmp_path, overrides=overrides) as h:
        await send(h)
        today = datetime.now(UTC).date()
        async with httpx.AsyncClient(transport=httpx.MockTransport(hook)) as client:
            done = await run_nightly(h.gateway, today, client=client)
    report = tmp_path / "reports" / f"{today}.md"
    assert done["report"] == str(report)
    assert report.exists()
    assert done["posted"] is True
    assert (tmp_path / "exports" / "requests" / f"date={today}").is_dir()
    [request] = seen
    body = request.content
    assert json.loads(body)["type"] == "daily_summary"
    assert request.headers["x-switchyard-signature"] == signature(body, "test-secret")


def test_the_nightly_job_waits_for_its_hour_in_utc() -> None:
    before = datetime(2026, 12, 2, 1, 30, tzinfo=UTC)
    after = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)
    assert seconds_until(before, 3) == 5400.0
    assert seconds_until(after, 3) == 23 * 3600.0


async def test_the_export_command_writes_parquet(tmp_path: Path) -> None:
    raw = fake_config_dict(tmp_path)
    config = tmp_path / "switchyard.yaml"
    config.write_text(yaml.safe_dump(raw))
    async with gateway_harness(tmp_path) as h:
        await send(h, 2)
    today: date = datetime.now(UTC).date()
    out = tmp_path / "cli-exports"
    result = CliRunner().invoke(
        cli,
        ["ledger", "export", "--since", str(today), "--out", str(out), "--config", str(config)],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["rows"]["requests"] == 2
    assert (out / "requests" / f"date={today}").is_dir()


async def test_old_routing_embeddings_are_pruned_and_feedback_is_kept(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        [request_id] = await send(h)
        path = ledger(h)
        old = utc_iso(datetime.now(UTC) - timedelta(days=181))
        conn = sqlite3.connect(path)
        with conn:
            conn.execute(
                "INSERT INTO request_embeddings VALUES (?, 'hash', 2, ?, ?)",
                ("gone", b"\x00\x00\x00\x00", old),
            )
            conn.execute(
                "INSERT INTO request_embeddings VALUES (?, 'hash', 2, ?, ?)",
                (request_id, b"\x00\x00\x00\x00", utc_iso(datetime.now(UTC))),
            )
            conn.execute(
                "INSERT INTO feedback (request_id, source, label, created_at) "
                "VALUES ('pruned-request', 'user', 'accept', ?)",
                (old,),
            )
        conn.close()
        pruned = prune(path, h.gateway.config, datetime.now(UTC))
        assert pruned.embeddings == 1
        assert count(path, "request_embeddings", request_id) == 1
        assert count(path, "feedback", "pruned-request") == 1
