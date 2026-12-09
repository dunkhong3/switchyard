"""The admin pages under `/ui`, rendered on the server with Jinja2 and no scripts (design section 13.6).

Every page but the login page needs a session, and every form posts a CSRF
token that must match the session's, so the pages work in a browser with
scripts turned off and the content security policy can forbid every script.
Changes go through the same functions as the admin API, so an approval
decided here is audited exactly like one decided with `curl`.
"""

from __future__ import annotations

import asyncio
import secrets
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from starlette.datastructures import FormData

from switchyard.api.governance_routes import DecisionBody, change_policy, decide
from switchyard.api.state import AppState
from switchyard.api.ui import queries
from switchyard.api.ui.auth import LOGIN_COOKIE, SESSION_COOKIE, UiSession, same
from switchyard.core.errors import ApprovalRequired, GatewayError
from switchyard.core.types import CanonicalRequest
from switchyard.cost.money import format_usd
from switchyard.execution import pipeline
from switchyard.execution.gateway import Gateway, Principal
from switchyard.governance.pacing import curve_share, linear_share
from switchyard.routing.virtual import all_policies

HERE = Path(__file__).parent
STATIC = HERE / "static"
templates = Jinja2Templates(directory=str(HERE / "templates"))
router = APIRouter(prefix="/ui")
# Where generated eval and benchmark reports are found, relative to the gateway's folder.
REPORT_ROOTS = ("docs/results", "results")


def _state(request: Request) -> AppState:
    state: AppState = request.app.state.sy
    return state


def _secure(gw: Gateway) -> bool:
    server = gw.config.server
    return bool(server.tls_certfile or server.behind_tls_proxy)


def _session(request: Request) -> UiSession | None:
    state = _state(request)
    session = state.ui.get(request.cookies.get(SESSION_COOKIE))
    # A login outlives a restart, so it also ends once its key is revoked.
    if session is not None and state.keys is not None and not state.keys.active(session.key_id):
        return None
    return session


def _to_login() -> RedirectResponse:
    return RedirectResponse("/ui/login", status_code=303)


def _page(
    request: Request,
    name: str,
    session: UiSession | None,
    status: int = 200,
    **context: Any,
) -> HTMLResponse:
    context.update(session=session, csrf=session.csrf if session else None)
    return templates.TemplateResponse(request, name, context, status_code=status)


def _text(form: FormData, name: str) -> str | None:
    value = form.get(name)
    return value.strip() if isinstance(value, str) and value.strip() else None


async def _checked_form(request: Request, session: UiSession) -> FormData | None:
    """The posted form, or None when its CSRF token is not the session's."""
    form = await request.form()
    return form if same(_text(form, "csrf"), session.csrf) else None


def _forbidden(request: Request, session: UiSession) -> HTMLResponse:
    return _page(
        request,
        "message.html",
        session,
        status=403,
        error="the form's token did not match this session, so nothing was changed",
    )


# Logging in and out.


def _login_page(request: Request, error: str | None = None, status: int = 200) -> HTMLResponse:
    token = secrets.token_urlsafe(32)
    response = _page(request, "login.html", None, status=status, login_csrf=token, error=error)
    response.set_cookie(
        LOGIN_COOKIE,
        token,
        max_age=600,
        path="/ui",
        httponly=True,
        samesite="strict",
        secure=_secure(_state(request).gateway),
    )
    return response


async def _admin_key(state: AppState, key: str | None) -> str | None:
    """The ID of an admin key, or None when the key is unknown or lacks the admin scope."""
    if state.gateway.config.auth.mode == "none":
        return "none"
    if key is None or state.keys is None:
        return None
    record = await state.keys.verify(key)
    return record.id if record is not None and record.has_scope("admin") else None


@router.get("/login", response_model=None)
async def login_form(request: Request) -> Response:
    if _session(request) is not None:
        return RedirectResponse("/ui/", status_code=303)
    return _login_page(request)


@router.post("/login", response_model=None)
async def login(request: Request) -> Response:
    state = _state(request)
    client = request.client.host if request.client else "unknown"
    form = await request.form()
    expected = request.cookies.get(LOGIN_COOKIE)
    if not expected or not same(_text(form, "csrf"), expected):
        return _login_page(request, "the login form expired, so try again", 403)
    if not state.ui.may_try(client):
        return _login_page(request, "too many failed logins, so wait a few minutes", 429)
    key_id = await _admin_key(state, _text(form, "key"))
    if key_id is None:
        state.ui.failed(client)
        return _login_page(request, "that is not a key with the admin scope", 401)
    state.ui.succeeded(client)
    session = state.ui.create(key_id)
    await state.ui.remember(session)
    response = RedirectResponse("/ui/", status_code=303)
    response.set_cookie(
        SESSION_COOKIE,
        session.token,
        max_age=int(state.ui.lifetime_s),
        path="/ui",
        httponly=True,
        samesite="strict",
        secure=_secure(state.gateway),
    )
    response.delete_cookie(LOGIN_COOKIE, path="/ui")
    return response


@router.post("/logout", response_model=None)
async def logout(request: Request) -> Response:
    session = _session(request)
    if session is None:
        return _to_login()
    if await _checked_form(request, session) is None:
        return _forbidden(request, session)
    token = request.cookies.get(SESSION_COOKIE)
    _state(request).ui.end(token)
    await _state(request).ui.forget(token)
    response = _to_login()
    response.delete_cookie(SESSION_COOKIE, path="/ui")
    return response


# Pages.


@router.get("/", response_model=None)
async def home(request: Request) -> Response:
    session = _session(request)
    if session is None:
        return _to_login()
    gw = _state(request).gateway
    await gw.ledger.flush()
    return _page(request, "home.html", session, today=await queries.today(gw))


@router.get("/decisions", response_model=None)
async def decisions(
    request: Request,
    app: str | None = None,
    model: str | None = None,
    status: str | None = None,
    q: str | None = None,
) -> Response:
    session = _session(request)
    if session is None:
        return _to_login()
    gw = _state(request).gateway
    await gw.ledger.flush()
    found = await queries.search(gw, app=app, model=model, status=status, request_id=q)
    filters = {"app": app or "", "model": model or "", "status": status or "", "q": q or ""}
    return _page(request, "decisions.html", session, rows=found, filters=filters)


async def _explorer(
    request: Request, session: UiSession, request_id: str, **extra: Any
) -> HTMLResponse:
    gw = _state(request).gateway
    found = await queries.decision(gw, request_id)
    if found is None:
        return _page(request, "message.html", session, status=404, error=f"no request {request_id}")
    policies = sorted(all_policies(gw.config.policies))
    return _page(request, "decision.html", session, d=found, policies=policies, **extra)


@router.get("/decisions/{request_id}", response_model=None)
async def decision(request: Request, request_id: str) -> Response:
    session = _session(request)
    if session is None:
        return _to_login()
    return await _explorer(request, session, request_id)


@router.post("/decisions/{request_id}/dry-run", response_model=None)
async def dry_run(request: Request, request_id: str) -> Response:
    """Decide a stored request again under another policy, without calling any model."""
    session = _session(request)
    if session is None:
        return _to_login()
    form = await _checked_form(request, session)
    if form is None:
        return _forbidden(request, session)
    gw = _state(request).gateway
    policy = _text(form, "policy")
    found = await queries.decision(gw, request_id)
    payload = (found or {}).get("payload")
    if not policy or found is None or not payload or payload["redacted"]:
        return await _explorer(
            request,
            session,
            request_id,
            error="only a request whose content was stored unredacted can be decided again",
        )
    stored = CanonicalRequest.model_validate(payload["request"])
    req = stored.model_copy(
        update={
            "request_id": gw.ids.new(),
            "received_at": gw.clock.now(),
            "controls": stored.controls.model_copy(update={"policy": policy, "dry_run": True}),
        }
    )
    summary = found["summary"]
    principal = Principal(key_id=str(summary["key_id"]), app=str(summary["app"]))
    try:
        body, _ = await pipeline.dry_run(gw, req, principal)
    except GatewayError as exc:
        return await _explorer(request, session, request_id, error=exc.message)
    replay = body["switchyard"]
    return await _explorer(
        request,
        session,
        request_id,
        replay={
            "policy": policy,
            "request_id": replay["request_id"],
            "chosen": replay["targets"][0]["model"] if replay["targets"] else None,
            "targets": replay["targets"],
            "trace": replay["decision"],
        },
    )


@router.get("/approvals", response_model=None)
async def approvals(request: Request, state: str = "pending") -> Response:
    session = _session(request)
    if session is None:
        return _to_login()
    gov = _state(request).gateway.governance
    shown = gov.approvals.list(state if state != "all" else None)
    return _page(request, "approvals.html", session, approvals=shown, state=state)


@router.post("/approvals/{approval_id}", response_model=None)
async def decide_approval(request: Request, approval_id: str) -> Response:
    session = _session(request)
    if session is None:
        return _to_login()
    form = await _checked_form(request, session)
    if form is None:
        return _forbidden(request, session)
    gw = _state(request).gateway
    verdict = _text(form, "verdict")
    standing: dict[str, Any] | None = None
    if _text(form, "standing") == "on":
        standing = {
            k: v
            for k, v in (
                ("cap_per_request_usd", _text(form, "cap_per_request_usd")),
                ("total_cap_usd", _text(form, "total_cap_usd")),
                ("until", _text(form, "until")),
            )
            if v is not None
        }
    try:
        if verdict not in ("approve", "deny"):
            raise ValueError("choose approve or deny")
        decide(
            gw,
            approval_id,
            verdict == "approve",
            f"key:{session.key_id}",
            DecisionBody(note=_text(form, "note"), standing=standing),
        )
    except (GatewayError, ValueError) as exc:
        message = exc.message if isinstance(exc, GatewayError) else str(exc)
        shown = gw.governance.approvals.list("pending")
        return _page(
            request,
            "approvals.html",
            session,
            status=400,
            approvals=shown,
            state="pending",
            error=message,
        )
    return RedirectResponse("/ui/approvals", status_code=303)


@router.get("/budgets", response_model=None)
async def budgets(request: Request) -> Response:
    session = _session(request)
    if session is None:
        return _to_login()
    gw = _state(request).gateway
    gov, now = gw.governance, gw.clock.now()
    rows: list[dict[str, Any]] = []
    for budget_id, account in sorted(gov.book.accounts.items()):
        status = gov.book.status(budget_id)
        limit = int(status["limit_nusd"])  # type: ignore[arg-type]
        spent = int(status["spent_nusd"])  # type: ignore[arg-type]
        pace = (
            curve_share(now, account.start, account.end, gov.traffic_curve)
            if gov.traffic_curve
            else linear_share(now, account.start, account.end)
        )
        rows.append(
            {
                **status,
                "limit_usd": format_usd(limit),
                "spent_usd": format_usd(spent),
                "reserved_usd": format_usd(int(status["reserved_nusd"])),  # type: ignore[arg-type]
                "spent_share": f"{spent / limit:.1%}" if limit else "n/a",
                "pace_share": f"{pace:.1%}",
            }
        )
    return _page(request, "budgets.html", session, budgets=rows)


@router.get("/policies", response_model=None)
async def policies(request: Request) -> Response:
    session = _session(request)
    if session is None:
        return _to_login()
    gw = _state(request).gateway
    return _page(
        request,
        "policies.html",
        session,
        versions=gw.governance.registry.versions(),
        manual=gw.config.lifecycle.promotion == "manual",
    )


@router.post("/policies/{name}/promote", response_model=None)
async def promote(request: Request, name: str) -> Response:
    session = _session(request)
    if session is None:
        return _to_login()
    form = await _checked_form(request, session)
    if form is None:
        return _forbidden(request, session)
    gw = _state(request).gateway
    version = _text(form, "version")
    message, error = None, None
    try:
        changed = change_policy(gw, name, "promote", version, f"key:{session.key_id}")
        message = f"{changed.name}@{changed.version} is now {changed.stage}"
    except ApprovalRequired as exc:
        approval = exc.details.get("approval_id")
        message = f"promoting {name}@{version} now waits for approval {approval} in the inbox"
    except GatewayError as exc:
        error = exc.message
    return _page(
        request,
        "policies.html",
        session,
        status=400 if error else 200,
        versions=gw.governance.registry.versions(),
        manual=gw.config.lifecycle.promotion == "manual",
        message=message,
        error=error,
    )


@router.get("/backends", response_model=None)
async def backends(request: Request) -> Response:
    session = _session(request)
    if session is None:
        return _to_login()
    return _page(request, "backends.html", session, rows=queries.backends(_state(request).gateway))


@router.get("/sessions/{session_id}", response_model=None)
async def session_page(request: Request, session_id: str) -> Response:
    session = _session(request)
    if session is None:
        return _to_login()
    gw = _state(request).gateway
    return _page(
        request,
        "session.html",
        session,
        session_id=session_id,
        states=gw.sessions.named(session_id),
        rows=await queries.session_requests(gw, session_id),
    )


def reports() -> list[str]:
    """Every generated report under the report folders, as paths relative to the gateway's folder."""
    found: list[str] = []
    for root in REPORT_ROOTS:
        found += sorted(str(p) for p in Path(root).glob("**/report.md"))
    return found


@router.get("/evals", response_model=None)
async def evals(request: Request, path: str | None = None) -> Response:
    session = _session(request)
    if session is None:
        return _to_login()
    listed = await asyncio.to_thread(reports)
    if path is None:
        return _page(request, "evals.html", session, reports=listed, shown=None)
    # Only a listed report can be shown, so no path can reach any other file.
    if path not in listed:
        return _page(request, "message.html", session, status=404, error=f"no report {path}")
    text = await asyncio.to_thread(Path(path).read_text)
    return _page(request, "evals.html", session, reports=listed, shown=path, text=text)
