"""Roles whose prompts hold something new each time, through the whole gateway (ADR 0056)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import delete, select

from support.gateway import GatewayHarness, gateway_harness
from switchyard.bench.changing_prompts import FIRST_NAMES, LAST_NAMES
from switchyard.core.config import PolicyConfig
from switchyard.cost.catalog import load_catalog
from switchyard.execution.preview import preview
from switchyard.execution.state import save_state
from switchyard.routing.recognize import Recognizer
from switchyard.telemetry.ledger.schema import prompt_roles

CLERK = "You are a clerk who reads invoices, and you answer with the sum and the date of each."
PLANNER = "You plan the week of a small team, and you never put two meetings in one hour."
CUSTOMERS = [
    f"{CLERK} The customer is {a} {b}." for a, b in zip(FIRST_NAMES, LAST_NAMES, strict=True)
]


async def ask(
    h: GatewayHarness,
    session: str,
    system: str,
    model: str = "switchyard/economy",
    *,
    fails: str | None = None,
    **controls: Any,
) -> tuple[str, str | None]:
    """The model that serves a request and the role that the router took it for. With `fails`, a
    label says that the session was solved unless that model served it."""
    asked = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Read the one of {session}."},
        ],
        "switchyard": {
            "session_id": session,
            "task": "extract",
            "include_trace": True,
            **controls,
        },
    }
    sent = await h.client.post("/v1/chat/completions", json=asked)
    assert sent.status_code == 200, sent.text
    served = sent.headers.get("x-switchyard-model", "")
    if fails is not None:
        await h.gateway.ledger.flush()
        label = "reject" if served == fails else "accept"
        about = {"request_id": sent.headers["x-switchyard-request-id"], "label": label}
        assert (await h.client.post("/v1/feedback", json=about)).status_code == 200
    decision = sent.json()["switchyard"]["decision"]
    return served, decision.get("features", {}).get("prompt_family")


async def test_a_role_whose_prompt_names_a_customer_learns_which_model_it_needs(
    tmp_path: Path,
) -> None:
    """Regression test for v1.2.1, in which every such prompt was a role of its own, so the model
    that did the rest of the task well kept getting the role that it failed."""
    async with gateway_harness(tmp_path) as h:
        for n in range(10):
            await ask(h, f"easy{n}", "You copy a number.", "fake/small", fails="fake/large")
        found = [
            await ask(h, f"hard{n}", system, fails="fake/small")
            for n, system in enumerate(CUSTOMERS)
        ]
    served = [model for model, _ in found]
    assert served[0] == "fake/small"
    assert set(served[5:]) == {"fake/large"}
    assert len({role for _, role in found}) == 1


async def test_roles_and_their_labels_outlive_a_restart_and_come_with_an_older_ledger(
    tmp_path: Path,
) -> None:
    async with gateway_harness(tmp_path) as h:
        _, clerk = await ask(h, "a", CUSTOMERS[0], fails="")
        assert await ask(h, "b", CUSTOMERS[1], fails="") == ("fake/large", clerk)
        _, planner = await ask(h, "c", PLANNER, fails="")
        assert clerk != planner
    async with gateway_harness(tmp_path) as h:
        assert [(await ask(h, s, CUSTOMERS[n]))[1] for n, s in enumerate("ad")] == [clerk] * 2
        assert (await ask(h, "e", PLANNER))[1] == planner
        assert [h.gateway.label_stats.sessions(r or "") for r in (clerk, planner)] == [2, 1]
        async with h.gateway.db.begin() as conn:
            kept = (await conn.execute(select(prompt_roles))).all()
            assert "customer" not in str(kept)
            # What is left is a ledger as the version before this rule wrote it.
            await conn.execute(delete(prompt_roles))
    async with gateway_harness(tmp_path) as h:
        # A prompt that never changes still has the name that its labels are under.
        assert (await ask(h, "f", PLANNER))[1] == planner
        assert h.gateway.label_stats.sessions(planner or "") == 1


async def test_an_app_that_stores_no_content_needs_a_secret_for_its_roles_to_be_saved(
    tmp_path: Path,
) -> None:
    stores = {"apps": {"default": {"store_content": "none"}}}
    for secret, saved in (("", 0), ("a secret", 1)):
        async with gateway_harness(tmp_path, overrides=stores) as h:
            h.gateway.recognizer = Recognizer(secret)
            await ask(h, f"of {secret}", PLANNER)
            await save_state(h.gateway)
            async with h.gateway.db.connect() as conn:
                found = (await conn.execute(select(prompt_roles))).all()
            assert len([r for r in found if r.runs]) == saved


async def test_each_prompt_of_a_session_keeps_its_role_and_counts_once(tmp_path: Path) -> None:
    close = [f"{PLANNER} You speak {language}." for language in ("English", "German")]
    async with gateway_harness(tmp_path) as h:
        # The second prompt is taken for the first one's, until that comes back on the same day.
        roles = [(await ask(h, s, close[n]))[1] for s, n in (("a", 0), ("b", 1), ("b", 1))]
        assert len(set(roles)) == 1
        known = h.gateway.recognizer.known["default"]
        assert known[str(roles[0])].sessions == 2
        await ask(h, "c", close[0])
        later = [(await ask(h, s, close[1]))[1] for s in ("b", "d")]
        assert later[0] == roles[0] != later[1]


async def test_a_preview_decides_each_request_as_the_role_that_it_had(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        # A preview runs without the gateway's secret, so it knows no prompt by its text.
        h.gateway.recognizer = Recognizer("a secret")
        for n in range(10):
            await ask(h, f"easy{n}", "You copy a number.", "fake/small", fails="fake/large")
        for n, system in enumerate(CUSTOMERS[:15]):
            served, _ = await ask(h, f"hard{n}", system, fails="fake/small")
        assert served == "fake/large"
        same = PolicyConfig(type="economy").model_dump(by_alias=True, mode="json")
        version = h.gateway.governance.registry.register("economy", same, "human:test").version
        await save_state(h.gateway)
        config = h.gateway.config
    report = await preview(config, load_catalog(config.catalog), "economy", version, 3600)
    assert report["requests"] == 15
    # By now the labels say what the role needs, so only its first sessions are decided otherwise.
    assert {(c["live"], c["candidate"]) for c in report["examples"]} == {
        ("fake/small", "fake/large")
    }


async def test_a_dry_run_leaves_no_role_behind(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        _, asked = await ask(h, "a", CUSTOMERS[0], dry_run=True)
        assert h.gateway.recognizer.known == {}
        _, sent = await ask(h, "a", CUSTOMERS[1])
        assert asked != sent
        assert (await ask(h, "b", CUSTOMERS[2], dry_run=True))[1] == sent
