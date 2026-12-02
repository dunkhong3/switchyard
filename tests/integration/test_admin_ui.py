"""The admin pages (acceptance checks of M14, design section 13.6)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import httpx

from support.gateway import GatewayHarness, gateway_harness
from switchyard.governance.approvals import Subject

CSRF = re.compile(r'name="csrf" value="([^"]+)"')
ASK = {
    "model": "switchyard/auto",
    "messages": [{"role": "user", "content": "Name a prime number."}],
    "max_tokens": 20,
}


def token(page: httpx.Response) -> str:
    found = CSRF.search(page.text)
    assert found is not None, page.text
    return found.group(1)


async def login(h: GatewayHarness, key: str | None = None) -> str:
    """Log in with the harness's admin key and return the session's CSRF token."""
    form = await h.client.get("/ui/login")
    done = await h.client.post("/ui/login", data={"key": key or h.key or "", "csrf": token(form)})
    assert done.status_code == 303, done.text
    return token(await h.client.get("/ui/"))


def pending(h: GatewayHarness) -> str:
    approval = h.gateway.governance.approvals.create(
        "large-model", Subject(kind="request", app="eval", key_id="k", model="fake/large")
    )
    return approval.id


async def test_pages_need_a_login_with_an_admin_key_and_a_strict_cookie(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, auth="keys") as h:
        assert h.keys is not None
        away = await h.client.get("/ui/")
        assert away.status_code == 303
        assert away.headers["location"] == "/ui/login"
        form = await h.client.get("/ui/login")
        assert form.status_code == 200
        policy = form.headers["content-security-policy"]
        assert "default-src 'self'" in policy
        assert "script-src 'none'" in policy
        assert form.headers["x-frame-options"] == "DENY"
        assert "<script" not in form.text
        wrong = await h.client.post("/ui/login", data={"key": "sk-sy-wrong", "csrf": token(form)})
        assert wrong.status_code == 401
        chat_only, _ = await h.keys.create("chat-only", scopes=("chat",))
        refused = await h.client.post("/ui/login", data={"key": chat_only, "csrf": token(wrong)})
        assert refused.status_code == 401
        done = await h.client.post("/ui/login", data={"key": h.key, "csrf": token(refused)})
        assert done.status_code == 303
        cookie = next(
            v for k, v in done.headers.multi_items() if k == "set-cookie" and "sy_session=" in v
        )
        assert "HttpOnly" in cookie
        assert "SameSite=strict" in cookie or "samesite=strict" in cookie.lower()
        assert "Path=/ui" in cookie
        home = await h.client.get("/ui/")
        assert home.status_code == 200
        assert "Today" in home.text
        # The API never gets the pages' headers, so streaming stays untouched.
        api = await h.client.get("/healthz")
        assert "content-security-policy" not in api.headers


async def test_failed_logins_are_limited_for_each_client(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, auth="keys") as h:
        form = await h.client.get("/ui/login")
        for _ in range(5):
            form = await h.client.post("/ui/login", data={"key": "nope", "csrf": token(form)})
            assert form.status_code == 401
        blocked = await h.client.post("/ui/login", data={"key": h.key, "csrf": token(form)})
        assert blocked.status_code == 429
        assert "sy_session" not in blocked.headers.get("set-cookie", "")


async def test_a_form_without_the_session_token_changes_nothing(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, auth="keys") as h:
        # A login form posted without its own cookie's token is refused before the key is read.
        h.client.cookies.clear()
        stale = await h.client.post("/ui/login", data={"key": h.key, "csrf": "made-up"})
        assert stale.status_code == 403
        await login(h)
        approval_id = pending(h)
        for data in (
            {"verdict": "approve"},
            {"verdict": "approve", "csrf": "made-up"},
        ):
            forged = await h.client.post(f"/ui/approvals/{approval_id}", data=data)
            assert forged.status_code == 403
        approval = h.gateway.governance.approvals.get(approval_id)
        assert approval is not None
        assert approval.state == "pending"


async def test_approving_from_the_inbox_is_audited_like_the_api(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, auth="keys") as h:
        csrf = await login(h)
        approval_id = pending(h)
        inbox = await h.client.get("/ui/approvals")
        assert approval_id in inbox.text
        done = await h.client.post(
            f"/ui/approvals/{approval_id}",
            data={"csrf": csrf, "verdict": "approve", "note": "fine for the report run"},
        )
        assert done.status_code == 303
        gov = h.gateway.governance
        approval = gov.approvals.get(approval_id)
        assert approval is not None
        assert approval.state == "approved"
        assert approval.note == "fine for the report run"
        assert approval.decider is not None
        assert approval.decider.startswith("key:")
        assert gov.audit.rows(5)[0]["action"] == "approval.approved"
        again = await h.client.post(
            f"/ui/approvals/{approval_id}", data={"csrf": csrf, "verdict": "deny"}
        )
        assert again.status_code == 400
        assert "not pending" in again.text


async def test_the_explorer_renders_a_decision_and_decides_it_again(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, auth="keys") as h:
        sent = await h.client.post(
            "/v1/chat/completions",
            json={**ASK, "switchyard": {"session_id": "s-ui"}},
            headers=h.headers(),
        )
        assert sent.status_code == 200, sent.text
        request_id = sent.headers["x-switchyard-request-id"]
        csrf = await login(h)
        listed = await h.client.get("/ui/decisions", params={"q": request_id[:12]})
        assert request_id in listed.text
        page = await h.client.get(f"/ui/decisions/{request_id}")
        assert page.status_code == 200
        for part in ("Candidates", "Attempts", "Decision trace", "Stored payload", "fake/small"):
            assert part in page.text
        assert "Name a prime number." in page.text
        replay = await h.client.post(
            f"/ui/decisions/{request_id}/dry-run", data={"csrf": csrf, "policy": "economy"}
        )
        assert replay.status_code == 200, replay.text
        assert "Under economy the request would go to" in replay.text
        session = await h.client.get("/ui/sessions/s-ui")
        assert request_id in session.text
        missing = await h.client.get("/ui/decisions/nothing-here")
        assert missing.status_code == 404


async def test_every_page_renders(tmp_path: Path) -> None:
    overrides: dict[str, Any] = {
        "budgets": [{"id": "daily", "scope": "app:eval", "period": "day", "limit_usd": 2.0}]
    }
    async with gateway_harness(tmp_path, auth="keys", overrides=overrides) as h:
        await login(h)
        for path, text in (
            ("/ui/budgets", "daily"),
            ("/ui/policies", "balanced"),
            ("/ui/backends", "fake-local"),
            ("/ui/evals", "reports"),
            ("/ui/approvals?state=all", "Approvals"),
        ):
            page = await h.client.get(path)
            assert page.status_code == 200, path
            assert text in page.text, path
        escape = await h.client.get("/ui/evals", params={"path": "../../pyproject.toml"})
        assert escape.status_code == 404
        style = await h.client.get("/ui/static/style.css")
        assert style.status_code == 200
        assert style.headers["x-content-type-options"] == "nosniff"


async def test_logging_out_ends_the_session(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, auth="keys") as h:
        csrf = await login(h)
        out = await h.client.post("/ui/logout", data={"csrf": csrf})
        assert out.status_code == 303
        assert (await h.client.get("/ui/")).status_code == 303
