"""The nightly job and its daily summary (design section 13.7).

Once a day, at `storage.nightly.hour_utc`, the gateway exports the day before
to Parquet, prunes the ledger by age, gives the freed pages back to the disk
and writes a summary of the day before to `var/reports/daily/<date>.md`, which
it can also post to the notification webhook. The summary gives the day's
spend, savings and traffic, the apps that spent most, anything that looks
wrong, such as a role that left a model because the model got worse or an app
whose roles the gateway can't recognize (`execution/roles.py`), and the audit
log's head, which is the same line the anchor file keeps, so a later change to
the audit log shows against either copy. Before the summary it checks the last
week's traffic for drift, whose alerts join the anomalies
(`execution/drift.py`), and refits every bandit policy's posterior and drafts
it for promotion (`execution/learning.py`). It also counts the router's labels
again from what is left of the ledger, because a pruned request takes its label
along and `switchyard label` stores labels that the running gateway has not
seen. `switchyard ledger nightly` runs the same steps by hand.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import text

from switchyard.execution.drift import detect
from switchyard.execution.feedback import load_labels
from switchyard.execution.gateway import Gateway
from switchyard.execution.learning import learn
from switchyard.execution.roles import LAST, NAME_THEM
from switchyard.governance.approvals import signature
from switchyard.telemetry.ledger.db import sqlite_path
from switchyard.telemetry.ledger.export import export
from switchyard.telemetry.ledger.retention import prune, vacuum

# A day's spend counts as a spike past this multiple of the mean of the seven days before it.
SPIKE = 2.0
ERROR_SHARE = 0.05
MIN_REQUESTS = 20


def _bounds(day: date) -> tuple[str, str]:
    return (
        f"{day.isoformat()}T00:00:00.000Z",
        f"{(day + timedelta(days=1)).isoformat()}T00:00:00.000Z",
    )


def _usd(nusd: float) -> str:
    return f"{nusd / 1e9:.4f}"


async def facts(gw: Gateway, day: date) -> dict[str, Any]:
    """The numbers a day's summary reports, from the ledger and the governance state."""
    start, end = _bounds(day)
    local = [p.id for p in gw.config.providers if p.local]
    async with gw.db.connect() as conn:
        total = (
            await conn.execute(
                text(
                    "SELECT COUNT(*), COALESCE(SUM(status = 'error'), 0), "
                    "COALESCE(SUM(cost_nusd), 0), COALESCE(SUM(cache_savings_nusd), 0) "
                    "FROM requests WHERE received_at >= :s AND received_at < :e "
                    "AND status != 'dry_run'"
                ),
                {"s": start, "e": end},
            )
        ).one()
        apps = (
            await conn.execute(
                text(
                    "SELECT app, COUNT(*), COALESCE(SUM(cost_nusd), 0) FROM requests "
                    "WHERE received_at >= :s AND received_at < :e AND status != 'dry_run' "
                    "GROUP BY app ORDER BY 3 DESC, 2 DESC LIMIT 5"
                ),
                {"s": start, "e": end},
            )
        ).fetchall()
        served_locally = 0
        if local:
            marks = ", ".join(f":b{i}" for i in range(len(local)))
            served_locally = (
                await conn.execute(
                    text(
                        "SELECT COUNT(DISTINCT a.request_id) FROM attempts a "
                        "JOIN requests r ON r.id = a.request_id "
                        "WHERE r.received_at >= :s AND r.received_at < :e AND a.status = 'ok' "
                        f"AND a.backend_id IN ({marks})"
                    ),
                    {"s": start, "e": end, **{f"b{i}": b for i, b in enumerate(local)}},
                )
            ).scalar_one()
        week_start, _ = _bounds(day - timedelta(days=7))
        before = (
            await conn.execute(
                text(
                    "SELECT substr(received_at, 1, 10), COALESCE(SUM(cost_nusd), 0) FROM requests "
                    "WHERE received_at >= :w AND received_at < :s GROUP BY 1"
                ),
                {"w": week_start, "s": start},
            )
        ).fetchall()
    requests, errors, cost, savings = (int(v) for v in total)
    gov = gw.governance
    seq, digest = gov.audit.head()
    return {
        "day": day.isoformat(),
        "requests": requests,
        "errors": errors,
        "cost_nusd": cost,
        "savings_nusd": savings,
        "local_share": served_locally / requests if requests else 0.0,
        "apps": [(str(a), int(n), int(c)) for a, n, c in apps],
        "previous_spend": [int(c) for _, c in before],
        "budgets_at_limit": sorted(
            b for b in gov.book.accounts if gov.book.status(b)["hard_reached"]
        ),
        "roles_left": [asdict(x) for x in gw.roles.left if start <= x.at < end],
        "new_roles": gw.new_roles.too_many_on(day.isoformat()),
        "audit_head": f"{seq} {digest}",
        "audit_broken_at": gov.audit.verify(),
    }


def anomalies(f: dict[str, Any]) -> list[str]:
    out: list[str] = []
    spent = [c for c in f["previous_spend"] if c > 0]
    if len(spent) >= 3 and f["cost_nusd"] > SPIKE * (sum(spent) / len(spent)):
        ratio = f["cost_nusd"] / (sum(spent) / len(spent))
        out.append(f"Spend was {ratio:.1f} times the mean of the days before it.")
    if f["requests"] >= MIN_REQUESTS and f["errors"] / f["requests"] > ERROR_SHARE:
        out.append(f"{f['errors'] / f['requests']:.1%} of requests failed.")
    for budget in f["budgets_at_limit"]:
        out.append(f"Budget {budget} is at its limit.")
    for left in f["roles_left"]:
        family = f"prompt family {left['prompt_family']}" if left["prompt_family"] else "prompts"
        out.append(
            f"{left['model']} solved only {round(left['solved'], 1):g} of its last "
            f"{round(left['sessions'], 1):g} labelled sessions of the {family} on the task "
            f"{left['task']} in the app {left['app']}, which it had done well before, so they now "
            f"go to {left['now']}."
        )
    for app, new in f["new_roles"].items():
        out.append(
            f"As many as {new} of the last {LAST} sessions of the app {app} had a role never seen "
            f"before, so the router can't learn from them. To change that, {NAME_THEM}."
        )
    if f["audit_broken_at"] is not None:
        out.append(f"The audit log's chain breaks at row {f['audit_broken_at']}.")
    return out


def _learning(learned: list[dict[str, Any]]) -> list[str]:
    lines = ["## Learning", ""]
    for item in learned:
        if "skipped" in item:
            lines.append(
                f"- The bandit policy {item['policy']} was not refitted, because it has only "
                f"{item['skipped']}."
            )
        else:
            verdict = (
                "passed its offline gate and moved to shadow"
                if item["passed"]
                else ("did not pass its offline gate and stays a draft")
            )
            lines.append(
                f"- The bandit policy {item['policy']} was refitted on {item['rows']} labelled "
                f"requests, and its draft {item['version']} {verdict}."
            )
    return [*lines, ""]


def render(
    f: dict[str, Any],
    learned: list[dict[str, Any]] | None = None,
    drift: dict[str, Any] | None = None,
) -> str:
    lines = [
        f"# Daily summary for {f['day']}",
        "",
        f"The gateway answered {f['requests']} requests in this UTC day, of which "
        f"{f['errors']} failed, and spent {_usd(f['cost_nusd'])} dollars while caching saved "
        f"{_usd(f['savings_nusd'])} dollars, with {f['local_share']:.0%} of requests served "
        "by a local model.",
        "",
    ]
    if f["apps"]:
        lines += ["| app | requests | spend (USD) |", "|---|---|---|"]
        lines += [f"| {a} | {n} | {_usd(c)} |" for a, n, c in f["apps"]]
        lines.append("")
    found = anomalies(f) + list((drift or {}).get("alerts", []))
    lines += ["## Anomalies", ""]
    lines += [f"- {a}" for a in found] if found else ["Nothing looked wrong."]
    lines.append("")
    if learned:
        lines += _learning(learned)
    lines += [
        "## Audit",
        "",
        f"The audit log's head is row and hash `{f['audit_head']}`, which the anchor file also "
        "records once a day.",
        "",
    ]
    return "\n".join(lines)


async def post(gw: Gateway, day: str, summary: str, client: httpx.AsyncClient) -> bool:
    """Send a summary to the notification webhook, signed like an approval notice."""
    cfg = gw.config.approvals.notify
    if not (gw.config.storage.nightly.post_summary and cfg.webhook_url):
        return False
    body = json.dumps({"type": "daily_summary", "date": day, "markdown": summary}).encode()
    headers = {"content-type": "application/json"}
    if cfg.hmac_secret is not None:
        headers["x-switchyard-signature"] = signature(body, cfg.hmac_secret.get_secret_value())
    try:
        await client.post(cfg.webhook_url, content=body, headers=headers, timeout=10)
    except httpx.HTTPError as exc:
        gw.log.warning("nightly.post_failed", error=type(exc).__name__)
        return False
    return True


async def run_nightly(
    gw: Gateway, day: date | None = None, client: httpx.AsyncClient | None = None
) -> dict[str, Any]:
    """Export, prune, vacuum and summarize, for the UTC day before today unless told another."""
    cfg = gw.config.storage.nightly
    now = gw.clock.now().astimezone(UTC)
    day = day or now.date() - timedelta(days=1)
    await gw.ledger.flush()
    done: dict[str, Any] = {"day": day.isoformat()}
    path = sqlite_path(gw.config.storage.db_url)
    if path is not None:
        done["exported"] = await asyncio.to_thread(
            export, path, Path(cfg.export_dir), day, day + timedelta(days=1)
        )
        pruned = await asyncio.to_thread(prune, path, gw.config, now)
        done["pruned"] = {
            "requests": pruned.requests,
            "payloads": pruned.payloads,
            "embeddings": pruned.embeddings,
        }
        done["free_pages"] = await asyncio.to_thread(vacuum, path)
    await load_labels(gw)
    done["drift"] = await detect(gw, now)
    done["learned"] = await learn(gw, now)
    summary = render(await facts(gw, day), done["learned"], done["drift"])
    report = Path(cfg.reports_dir) / f"{day.isoformat()}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(summary)
    done["report"] = str(report)
    if client is not None:
        done["posted"] = await post(gw, day.isoformat(), summary, client)
    else:
        async with httpx.AsyncClient() as own:
            done["posted"] = await post(gw, day.isoformat(), summary, own)
    gw.log.info("nightly.done", **{k: v for k, v in done.items() if k != "exported"})
    return done


def seconds_until(now: datetime, hour_utc: int) -> float:
    """How long until the next `hour_utc` o'clock in UTC, which is tomorrow's once today's has passed."""
    now = now.astimezone(UTC)
    target = now.replace(hour=hour_utc, minute=0, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return (target - now).total_seconds()


async def nightly_loop(gw: Gateway) -> None:
    while True:
        await asyncio.sleep(seconds_until(gw.clock.now(), gw.config.storage.nightly.hour_utc))
        try:
            await run_nightly(gw)
        except Exception as exc:  # one failed night must not stop the next
            gw.log.warning("nightly.failed", error=type(exc).__name__, detail=str(exc)[:200])
