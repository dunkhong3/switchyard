"""Where a request meets budgets, approvals, leases and policy stages (design section 11).

`Governance` holds the stores of `switchyard.governance` for one gateway. A
request's scope names its app, key, lease and the budgets its key and app
list, and every attempt reserves its worst-case cost against the budgets of
that scope before it is sent and settles to its real cost afterwards, which
is how concurrent requests can never overspend together. The worst case is
every prompt token at full price with no cache hits, plus any planned cache
write, plus the full output limit, with 10% more when the token count is an
estimate. Approval rules are checked after routing, and policy stages decide
which version of a policy a request uses, with the live versions cached and
refreshed every few seconds, because nothing on the request path reads the
database.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from switchyard.core.config import ApprovalRuleConfig, PolicyConfig, SwitchyardConfig
from switchyard.core.config_load import resolve_app
from switchyard.core.errors import (
    ApprovalRequired,
    Infeasible,
    LeaseExhausted,
    ModelNotAllowed,
    NotFound,
)
from switchyard.governance.approvals import (
    Approval,
    ApprovalRefused,
    ApprovalStore,
    Subject,
    first_match,
    notification,
    signature,
)
from switchyard.governance.audit import AuditLog
from switchyard.governance.budgets import Budget, Scope
from switchyard.governance.leases import LeaseError, LeaseStore, new_lease_id
from switchyard.governance.lifecycle import PolicyRegistry, in_canary, version_of
from switchyard.governance.pacing import Pacer, curve_share, linear_share
from switchyard.governance.reservations import BudgetBook, BudgetExceeded, Reservation
from switchyard.governance.store import GovernanceStore, governance_path
from switchyard.routing.virtual import all_policies
from switchyard.telemetry.logging import get_logger

ESTIMATE_MARGIN = 1.10


@dataclass
class PolicyStages:
    """One policy name's live, canary and shadow configs as the gateway last read them."""

    live: tuple[str, PolicyConfig] | None = None
    canary: tuple[str, PolicyConfig] | None = None
    shadows: list[tuple[str, PolicyConfig]] = field(
        default_factory=lambda: list[tuple[str, PolicyConfig]]()
    )


class Governance:
    def __init__(
        self,
        config: SwitchyardConfig,
        db_path: Path | None,
        *,
        lease_ids: Callable[[], str] = new_lease_id,
    ) -> None:
        self.config = config
        self.db_path = db_path
        self.log = get_logger(component="governance")
        self.store = GovernanceStore(governance_path(db_path))
        self.audit = AuditLog(self.store)
        self.book = BudgetBook(self.store, [Budget.from_config(b) for b in config.budgets])
        self.approvals = ApprovalStore(
            self.store, expiry_s=config.approvals.expiry_s, on_decision=self._audit_decision
        )
        self.leases = LeaseStore(self.store, max_ttl_s=config.leases.max_ttl_s, new_id=lease_ids)
        self.registry = PolicyRegistry(self.store, self.audit)
        self.stages: dict[str, PolicyStages] = {}
        self.session_leases: dict[str, str] = {}
        self.pacer = Pacer(
            eta=config.pacing.eta, soft_multiplier=config.pacing.soft_lambda_multiplier
        )
        # Traffic by hour of the week from the ledger, which F(t) follows once a week of history exists.
        self.traffic_curve: list[float] = []

    def start(self) -> None:
        """Settle reservations a crash left open, bring back active leases and register the config's policies."""
        settled = self.book.recover()
        if settled:
            self.audit.append("system", "budget.recover", "budgets", {"settled": settled})
        for row in self.store.query("SELECT id FROM leases WHERE state = 'active'"):
            lease = self.leases.get(str(row["id"]))
            if lease is not None and lease.state == "active":
                self.book.add(lease.budget)
        self.register_policies()

    def register_policies(self) -> None:
        """Register the config's policies, where a new name goes live and a changed one waits
        for promotion, as at startup, and read every policy's stages again."""
        for name, policy in all_policies(self.config.policies).items():
            config = policy.model_dump(by_alias=True, mode="json")
            live = self.registry.live(name)
            if live is None:
                self.registry.register(name, config, "config", stage="live")
            elif live.version != version_of(config):
                self.registry.register(name, config, "config")
                self.log.warning(
                    "policy.config_not_live",
                    policy=name,
                    config_version=version_of(config),
                    live_version=live.version,
                )
        self.refresh()

    def audit_append(
        self, actor: str, action: str, obj: str, details: dict[str, Any] | None = None
    ) -> int:
        return self.audit.append(actor, action, obj, details)

    def close(self) -> None:
        self.store.close()

    def refresh(self) -> None:
        """Re-read every policy's stages, which the CLI may have changed in another process."""
        stages: dict[str, PolicyStages] = {}
        for v in self.registry.versions():
            entry = stages.setdefault(v.name, PolicyStages())
            pair = (v.version, PolicyConfig.model_validate(v.config))
            if v.stage == "live":
                entry.live = pair
            elif v.stage == "canary":
                entry.canary = pair
            elif v.stage == "shadow":
                entry.shadows.append(pair)
        self.stages = stages

    def policy_for(
        self, name: str, base: PolicyConfig, unit_id: str
    ) -> tuple[PolicyConfig, str | None]:
        """The config a request uses for a policy name, which is the canary's for its share of traffic."""
        stages = self.stages.get(name)
        if stages is None:
            return base, None
        if stages.canary is not None and in_canary(
            name, unit_id, self.config.lifecycle.canary.share
        ):
            return stages.canary[1], "canary"
        if stages.live is not None:
            return stages.live[1], "live"
        return base, None

    # Budgets.

    def scope(
        self,
        app: str,
        app_budgets: list[str],
        key_id: str,
        key_budgets: tuple[str, ...],
        lease_id: str | None,
    ) -> Scope:
        return Scope(
            app=app, key_id=key_id, lease_id=lease_id, key_budgets=tuple(app_budgets) + key_budgets
        )

    def budget_ids(self, scope: Scope) -> tuple[str, ...]:
        return tuple(a.budget.id for a in self.book.in_scope(scope, local=False, synthetic=True))

    def exhausted(self, scope: Scope) -> tuple[str, ...]:
        """Budgets in scope that make paid models infeasible, which are those set to fall back on local models."""
        return tuple(
            b.id for b in self.book.exhausted(scope, synthetic=True) if b.on_hard == "local_only"
        )

    async def reserve(
        self, key: str, scope: Scope, worst_nusd: int, *, local: bool, synthetic: bool, exact: bool
    ) -> Reservation:
        amount = worst_nusd if exact else math.ceil(worst_nusd * ESTIMATE_MARGIN)
        try:
            return await self.book.reserve(key, scope, amount, local=local, synthetic=synthetic)
        except BudgetExceeded as exc:
            budget = exc.budget
            if budget.period == "lease" and budget.on_hard == "error":
                raise LeaseExhausted(
                    f"lease {budget.id.removeprefix('lease:')} cannot cover this call"
                ) from exc
            raise Infeasible(
                f"budget {budget.id} cannot cover this call",
                reason="budget_exhausted",
                budget=budget.id,
            ) from exc

    async def settle(self, reservation: Reservation | None, actual_nusd: int | None) -> None:
        if reservation is not None:
            await self.book.settle(reservation, actual_nusd or 0)

    def pace(self, now: datetime | None = None) -> None:
        """One minute's step of the pacing controller for every app that has a budget of its own."""
        moment = now or datetime.now(UTC)
        for account in list(self.book.accounts.values()):
            kind, _, app = account.budget.scope.partition(":")
            if kind != "app" or app not in self.config.apps:
                continue
            status = self.book.status(account.budget.id)
            share = (
                curve_share(moment, account.start, account.end, self.traffic_curve)
                if self.traffic_curve
                else linear_share(moment, account.start, account.end)
            )
            self.pacer.update(
                app,
                self._base_lambda(app),
                float(status["spent_nusd"]),  # type: ignore[arg-type]
                float(account.budget.limit_nusd),
                share,
                soft=bool(status["soft_reached"]) and account.budget.on_soft == "raise_lambda",
            )

    def _base_lambda(self, app: str) -> float:
        policy = all_policies(self.config.policies).get(resolve_app(self.config, app).policy)
        return policy.lambda_.init if policy is not None else 40.0

    def lambda_for(self, app: str) -> float:
        """The app's current lambda under its own policy, which the `switchyard_lambda` gauge shows."""
        return self.pacer.lambda_for(app, self._base_lambda(app))

    # Leases.

    def lease_for(
        self, lease_id: str | None, session_id: str | None, *, app: str, key_id: str
    ) -> str | None:
        """The lease a request spends from, checking it may, and remembering it for its session."""
        if (
            lease_id is None
            and session_id is not None
            and self.config.sessions.inherit_lease_in_session
        ):
            lease_id = self.session_leases.get(session_id)
        if lease_id is None:
            return None
        try:
            lease = self.leases.check(lease_id, app=app, key_id=key_id)
        except LeaseError as exc:
            if exc.code == "not_found":
                raise NotFound(str(exc), param="switchyard.lease_id") from exc
            if exc.code == "lease_pending":
                raise ApprovalRequired(str(exc), approval_id=exc.approval_id) from exc
            if exc.code in ("lease_forbidden", "model_not_allowed"):
                raise ModelNotAllowed(str(exc)) from exc
            raise LeaseExhausted(str(exc)) from exc
        if lease.budget.id not in self.book.accounts:
            self.book.add(lease.budget)
        if session_id is not None:
            self.session_leases[session_id] = lease.id
        return lease.id

    # Approvals.

    def rules(self, scope: Scope) -> list[ApprovalRuleConfig]:
        """The configured rules plus one for each budget in scope set to require approval when spent."""
        rules = list(self.config.approvals.rules)
        for budget in self.book.exhausted(scope, synthetic=True):
            if budget.on_hard == "require_approval":
                rules.append(
                    ApprovalRuleConfig(
                        name=f"budget:{budget.id}", when={"estimated_cost_usd_gt": 0.0}
                    )
                )
        return rules

    def check(self, subject: Subject, scope: Scope) -> ApprovalRuleConfig | None:
        return first_match(self.rules(scope), subject)

    def resend(self, approval_id: str, *, key_id: str, app: str, fingerprint: str) -> Approval:
        try:
            return self.approvals.check_resend(
                approval_id, key_id=key_id, app=app, fingerprint=fingerprint
            )
        except ApprovalRefused as exc:
            raise ApprovalRequired(str(exc), approval_id=approval_id, reason=exc.reason) from exc

    async def notify(
        self, approval: Approval, client: httpx.AsyncClient, preview: str | None = None
    ) -> None:
        cfg = self.config.approvals.notify
        if not cfg.webhook_url:
            return
        body = json.dumps(
            notification(
                approval, cfg.format, preview if self.config.approvals.include_preview else None
            )
        ).encode()
        headers = {"content-type": "application/json"}
        if cfg.hmac_secret is not None:
            headers["x-switchyard-signature"] = signature(body, cfg.hmac_secret.get_secret_value())
        try:
            await client.post(cfg.webhook_url, content=body, headers=headers, timeout=10)
        except httpx.HTTPError as exc:
            self.log.warning(
                "approval.notify_failed", approval=approval.id, error=type(exc).__name__
            )

    def promotion_approval(self, name: str, version: str) -> Approval:
        """The approval of scope 'promotion' for a version, asking for one when there is none yet (H7)."""
        ref = f"{name}@{version}"
        for approval in self.approvals.list(None, limit=1_000):
            if approval.scope != "promotion" or approval.summary.get("policy") != ref:
                continue
            if approval.state in ("approved", "pending"):
                return approval
        subject = Subject("promotion", "default", "system")
        return self.approvals.create(
            "promotion", subject, scope="promotion", summary={"policy": ref}
        )

    def _audit_decision(self, approval: Approval) -> None:
        self.audit.append(
            approval.decider or "unknown",
            f"approval.{approval.state}",
            approval.id,
            {"rule": approval.rule, "scope": approval.scope, "note": approval.note},
        )
        if approval.state == "approved" and approval.scope == "lease":
            for row in self.store.query(
                "SELECT id FROM leases WHERE approval_id = ?", (approval.id,)
            ):
                self.leases.activate(str(row["id"]))
                lease = self.leases.get(str(row["id"]))
                if lease is not None:
                    self.book.add(lease.budget)

    def anchor_if_due(self, path: Path) -> bool:
        """Write the audit log's head to the anchor file unless today's line is already there."""
        today = datetime.now(UTC).date().isoformat()
        lines = path.read_text().split() if path.exists() else []
        if today in lines:
            return False
        self.audit.anchor(path)
        return True

    async def anchor_daily(self, path: Path) -> None:
        """Anchor once an hour if today has no line yet, on the event loop's own thread.

        It once ran in a worker thread, which a gateway stopping at that moment
        could not stop, so the store was closed under its query and the process
        crashed. One query and one short file append take well under a
        millisecond, so the loop can afford them.
        """
        while True:
            with contextlib.suppress(OSError):
                self.anchor_if_due(path)
            await asyncio.sleep(3600)


__all__ = ["Governance", "Subject"]
