"""What the operator sees of a role that leaves a model because the model got worse (ADR 0054), and of
an app whose roles the gateway can't recognize (ADR 0056)."""

from __future__ import annotations

import random
from datetime import UTC, datetime
from pathlib import Path

from structlog.testing import capture_logs

from support.gateway import GatewayHarness, gateway_harness
from switchyard.api.ui.queries import alerts
from switchyard.bench.changing_prompts import WORDS
from switchyard.execution.feedback import record
from switchyard.execution.nightly import facts, render

CLERK = {"role": "system", "content": "You are a clerk who reads invoices."}


async def session(
    h: GatewayHarness, n: int, model: str = "switchyard/economy", fails: str | None = None
) -> str:
    """One session of the role, which the model that serves it solves unless it is the one that
    `fails`, and the label that says so. It returns the model."""
    asked = {
        "model": model,
        "messages": [CLERK, {"role": "user", "content": f"Read invoice {n}."}],
        "switchyard": {"session_id": f"s{n}", "task": "extract"},
    }
    sent = await h.client.post("/v1/chat/completions", json=asked)
    assert sent.status_code == 200, sent.text
    await h.gateway.ledger.flush()
    served = sent.headers["x-switchyard-model"]
    label = "reject" if served == fails else "accept"
    request_id = sent.headers["x-switchyard-request-id"]
    await record(h.gateway, request_id=request_id, source="user", label=label)
    return served


async def summary(h: GatewayHarness) -> str:
    return render(await facts(h.gateway, datetime.now(UTC).date()))


async def test_a_role_that_leaves_a_worse_model_is_in_the_log_the_metrics_and_the_summary(
    tmp_path: Path,
) -> None:
    async with gateway_harness(tmp_path) as h:
        with capture_logs() as logs:
            # An app that names the model itself teaches the router what the task is like for it.
            for n in range(10):
                await session(h, n, "fake/small")
            for n in range(10, 45):
                assert await session(h, n) == "fake/small"
            assert "Nothing looked wrong." in await summary(h)
            served = [await session(h, n, fails="fake/small") for n in range(45, 60)]
        failures = served.index("fake/large")
        assert failures <= 7
        assert set(served[failures:]) == {"fake/large"}
        [left] = [x for x in logs if x["event"] == "role.left_model"]
        family = left["prompt_family"]
        assert left == {
            "component": "gateway",
            "event": "role.left_model",
            "log_level": "warning",
            "app": "default",
            "task": "extract",
            "prompt_family": family,
            "model": "fake/small",
            "solved": 30 - failures,
            "sessions": 30,
            "now": "fake/large",
        }
        labels = f'{{app="default",model="fake/small",prompt_family="{family}",task="extract"}}'
        metrics = (await h.client.get("/metrics")).text
        assert f"switchyard_roles_left_total{labels} 1.0" in metrics
        solved = (30 - failures) / 30
        assert f"switchyard_role_left_solved_ratio{labels} {solved}" in metrics
        said = (
            f"fake/small solved only {30 - failures} of its last 30 labelled sessions of the "
            f"prompt family {family} on the task extract in the app default, which it had done "
            "well before, so they now go to fake/large."
        )
        assert said in await summary(h)
    async with gateway_harness(tmp_path) as h:
        # The report and the model that each role is on outlive a restart.
        assert said in await summary(h)
        assert list(h.gateway.roles.on.values()) == ["fake/large"]


async def test_an_app_whose_roles_cannot_be_recognized_is_told_what_to_do(tmp_path: Path) -> None:
    """Each prompt is written anew, so nothing says what role it is of (ADR 0056)."""
    rng = random.Random(7)

    def anew() -> str:
        return " ".join(rng.choice(WORDS) for _ in range(40))

    async def ask(h: GatewayHarness, app: str, n: int, system: str, **headers: str) -> None:
        asked = {
            "model": "switchyard/economy",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": "Go."}],
        }
        about = {"x-switchyard-app": app, "x-switchyard-session": f"{app}{n}", **headers}
        sent = await h.client.post("/v1/chat/completions", json=asked, headers=about)
        assert sent.status_code == 200, sent.text

    def share(text: str, app: str) -> float:
        [line] = [
            x
            for x in text.splitlines()
            if x.startswith(f'switchyard_new_roles_ratio{{app="{app}"}}')
        ]
        return float(line.split()[-1])

    what = (
        "name the role of each request in the x-switchyard-role header, with the same name in "
        "every session of that role"
    )
    said = (
        "As many as 26 of the last 50 sessions of the app default had a role never seen before, so "
        f"the router can't learn from them. To change that, {what}."
    )
    apps = {"apps": {"default": {}, "fixed": {}, "named": {}}}
    async with gateway_harness(tmp_path, overrides=apps) as h:
        with capture_logs() as logs:
            for n in range(76):
                assert [x for x in logs if x["event"] == "role.unrecognized"] == []
                assert alerts(h.gateway) == []
                await ask(h, "default", n, anew())
                await ask(h, "fixed", n, CLERK["content"])
                await ask(h, "named", n, anew(), **{"x-switchyard-role": "clerk"})
        [told] = [x for x in logs if x["event"] == "role.unrecognized"]
        assert told == {
            "component": "gateway",
            "event": "role.unrecognized",
            "log_level": "warning",
            "app": "default",
            "new_roles": 26,
            "sessions": 50,
            "what_to_do": what,
        }
        metrics = (await h.client.get("/metrics")).text
        assert [share(metrics, app) for app in ("default", "fixed", "named")] == [0.52, 0.0, 0.0]
        [alert] = alerts(h.gateway)
        assert alert.startswith("26 of the last 50 sessions of the app default had a role never")
        assert what in alert
        assert said in await summary(h)
    async with gateway_harness(tmp_path, overrides=apps) as h:
        # What it counted outlives a restart, and so does the day on which it was too much.
        assert said in await summary(h)
        assert len(alerts(h.gateway)) == 1
        assert share((await h.client.get("/metrics")).text, "default") == 0.52
