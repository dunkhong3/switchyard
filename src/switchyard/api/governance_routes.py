"""Leases for clients, and the admin API for approvals, budgets, policies and the audit log (design sections 11 and 13.6).

`POST /v1/leases` opens a lease, which is active at once unless a rule such
as 'big-lease' wants a human first, `GET /v1/leases/{id}` reads it and
`POST /v1/leases/{id}/close` closes it and returns the summary of its run.
Everything under `/admin` needs the admin scope, and every change it makes
is written to the audit log with the calling key as the actor.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from switchyard.api.auth import authenticate
from switchyard.api.state import AppState
from switchyard.core.errors import ApprovalRequired, InvalidRequestError, ModelNotAllowed, NotFound
from switchyard.cost.money import usd_to_nusd
from switchyard.execution.gateway import Gateway, Principal
from switchyard.governance.approvals import Subject
from switchyard.governance.leases import LeaseError
from switchyard.governance.lifecycle import PromotionRefused

router = APIRouter()


class LeaseBody(BaseModel):
    app: str | None = None
    max_usd: float = Field(gt=0.0)
    ttl_s: int = Field(gt=0)
    max_requests: int | None = Field(default=None, gt=0)
    purpose: str | None = Field(default=None, max_length=500)
    allowed_models: list[str] = Field(default_factory=lambda: ["*"])
    on_exhausted: str | None = None


class DecisionBody(BaseModel):
    note: str | None = Field(default=None, max_length=1000)
    standing: dict[str, Any] | None = None


class LimitBody(BaseModel):
    limit_usd: float = Field(ge=0.0)


class VersionBody(BaseModel):
    version: str


async def _caller(request: Request, scope: str) -> tuple[Gateway, Principal]:
    state: AppState = request.app.state.sy
    principal = await authenticate(request, state.gateway.config, state.keys, scope=scope)
    return state.gateway, principal


def _actor(principal: Principal) -> str:
    return f"key:{principal.key_id}"


@router.post("/v1/leases")
async def open_lease(body: LeaseBody, request: Request) -> dict[str, Any]:
    gw, principal = await _caller(request, "leases")
    gov = gw.governance
    app = body.app or principal.app
    if app != principal.app and "admin" not in principal.scopes:
        raise ModelNotAllowed(f"this key may not open leases for app {app}")
    on_exhausted = body.on_exhausted or gw.config.leases.default_on_exhausted
    if on_exhausted not in ("local_only", "require_approval", "error"):
        raise InvalidRequestError(
            "on_exhausted must be local_only, require_approval or error", param="on_exhausted"
        )
    subject = Subject("lease", app, principal.key_id, lease_max_usd=body.max_usd)
    rule = gov.check(subject, gov.scope(app, [], principal.key_id, principal.budget_ids, None))
    approval = None
    if rule is not None:
        approval = gov.approvals.create(
            rule.name,
            subject,
            scope="lease",
            summary={"max_usd": body.max_usd, "purpose": body.purpose},
        )
    try:
        lease = gov.leases.create(
            app=app,
            key_id=principal.key_id,
            max_usd=body.max_usd,
            ttl_s=body.ttl_s,
            max_requests=body.max_requests,
            purpose=body.purpose,
            allowed_models=body.allowed_models,
            on_exhausted=on_exhausted,
            approval_id=approval.id if approval else None,
        )
    except LeaseError as exc:
        raise InvalidRequestError(str(exc)) from exc
    if lease.state == "active":
        gov.book.add(lease.budget)
    return lease.public()


def _own_lease(gw: Gateway, principal: Principal, lease_id: str) -> Any:
    lease = gw.governance.leases.get(lease_id)
    if lease is None or (lease.key_id != principal.key_id and "admin" not in principal.scopes):
        raise NotFound(f"no lease {lease_id} for this key")
    return lease


@router.get("/v1/leases/{lease_id}")
async def read_lease(lease_id: str, request: Request) -> dict[str, Any]:
    gw, principal = await _caller(request, "leases")
    lease = _own_lease(gw, principal, lease_id)
    out: dict[str, Any] = lease.public()
    if lease.summary is None:
        out["usage"] = gw.governance.leases.summary(lease_id)
    return out


@router.post("/v1/leases/{lease_id}/close")
async def close_lease(lease_id: str, request: Request) -> dict[str, Any]:
    gw, principal = await _caller(request, "leases")
    _own_lease(gw, principal, lease_id)
    gov = gw.governance
    summary = gov.leases.close(lease_id)
    gov.book.remove(f"lease:{lease_id}")
    return {"id": lease_id, "state": "closed", "summary": summary}


@router.get("/admin/approvals")
async def list_approvals(request: Request, state: str | None = None) -> dict[str, Any]:
    gw, _ = await _caller(request, "admin")
    return {"data": [a.public() for a in gw.governance.approvals.list(state)]}


@router.post("/admin/approvals/{approval_id}/{verdict}")
async def decide_approval(
    approval_id: str, verdict: str, body: DecisionBody, request: Request
) -> dict[str, Any]:
    gw, principal = await _caller(request, "admin")
    if verdict not in ("approve", "deny"):
        raise NotFound(f"no action {verdict}")
    decided = decide(gw, approval_id, verdict == "approve", _actor(principal), body)
    return decided.public()


def decide(gw: Gateway, approval_id: str, approve: bool, actor: str, body: DecisionBody) -> Any:
    """Decide an approval for the admin API and the admin pages alike, with caps given in dollars."""
    standing = None
    if body.standing:
        standing = dict(body.standing)
        for key in ("cap_per_request_usd", "total_cap_usd"):
            if standing.get(key) is not None:
                standing[key.replace("_usd", "_nusd")] = usd_to_nusd(
                    Decimal(repr(float(standing.pop(key))))
                )
    try:
        return gw.governance.approvals.decide(
            approval_id, approve=approve, decider=actor, note=body.note, standing=standing
        )
    except KeyError as exc:
        raise NotFound(f"no approval {approval_id}") from exc
    except ValueError as exc:
        raise InvalidRequestError(str(exc)) from exc


@router.get("/admin/budgets")
async def budgets(request: Request) -> dict[str, Any]:
    gw, _ = await _caller(request, "admin")
    book = gw.governance.book
    return {"data": [book.status(b) for b in sorted(book.accounts)]}


@router.put("/admin/budgets/{budget_id}")
async def set_budget(budget_id: str, body: LimitBody, request: Request) -> dict[str, Any]:
    gw, principal = await _caller(request, "admin")
    gov = gw.governance
    if budget_id not in gov.book.accounts:
        raise NotFound(f"no budget {budget_id}")
    before = gov.book.accounts[budget_id].budget.limit_nusd
    limit = usd_to_nusd(Decimal(repr(body.limit_usd)))
    gov.book.set_limit(budget_id, limit, _actor(principal))
    gov.audit.append(
        _actor(principal), "budget.limit", budget_id, {"from_nusd": before, "to_nusd": limit}
    )
    return gov.book.status(budget_id)


@router.get("/admin/policies")
async def policies(request: Request) -> dict[str, Any]:
    gw, _ = await _caller(request, "admin")
    return {
        "data": [
            {
                "name": v.name,
                "version": v.version,
                "stage": v.stage,
                "author": v.author,
                "reports": sorted(v.reports),
            }
            for v in gw.governance.registry.versions()
        ]
    }


@router.post("/admin/policies/{name}/{action}")
async def policy_action(
    name: str, action: str, request: Request, body: VersionBody | None = None
) -> dict[str, Any]:
    gw, principal = await _caller(request, "admin")
    changed = change_policy(gw, name, action, body.version if body else None, _actor(principal))
    return {"name": changed.name, "version": changed.version, "stage": changed.stage}


def change_policy(gw: Gateway, name: str, action: str, version: str | None, actor: str) -> Any:
    """Move a policy version between stages for the admin API and the admin pages alike."""
    gov = gw.governance
    try:
        if action == "rollback":
            changed = gov.registry.rollback(name, actor)
        elif version is None:
            raise InvalidRequestError("this action needs a version", param="version")
        elif action == "promote":
            manual = gw.config.lifecycle.promotion == "manual"
            approver = None
            if manual:
                approval = gov.promotion_approval(name, version)
                if approval.state != "approved":
                    raise ApprovalRequired(
                        f"promoting {name}@{version} needs a human's approval",
                        approval_id=approval.id,
                    )
                approver = approval.decider
            changed = gov.registry.promote(name, version, actor, manual=manual, approver=approver)
        elif action == "shadow":
            gov.registry.shadow(name, version, actor)
            changed = gov.registry.get(name, version)
        elif action == "canary":
            gov.registry.canary(name, version, actor)
            changed = gov.registry.get(name, version)
        else:
            raise NotFound(f"no action {action}")
    except PromotionRefused as exc:
        raise InvalidRequestError(str(exc)) from exc
    except KeyError as exc:
        raise NotFound(str(exc)) from exc
    gov.refresh()
    assert changed is not None
    return changed


@router.get("/admin/audit")
async def audit(request: Request, limit: int = 100) -> dict[str, Any]:
    gw, _ = await _caller(request, "admin")
    log = gw.governance.audit
    return {"data": log.rows(min(limit, 1_000)), "first_broken": log.verify()}
