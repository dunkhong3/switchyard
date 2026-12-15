"""Leases, which give an agent run one budget envelope behind a single approval (design section 11.4).

A lease names its app, a spending cap, a lifetime of at most a day, an
optional cap on requests and the models it may use. Requests that carry its
ID add the lease's own budget to their scope, so the reservations of
design section 11.2 keep the run inside its cap even under concurrency. When
the lease cannot cover the next call, its `on_exhausted` setting decides,
which is 'local_only' by default, so the run goes on with local models,
'require_approval', or 'error', which answers 402 `lease_exhausted`.
Closing a lease stores a summary of its run, such as its spend, calls,
models and the share served locally.
"""

from __future__ import annotations

import fnmatch
import json
import secrets
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from switchyard.cost.money import nusd_to_usd, usd_to_nusd
from switchyard.governance.budgets import Budget
from switchyard.governance.store import GovernanceStore


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="microseconds")


def _utc_now() -> datetime:
    return datetime.now(UTC)


def new_lease_id() -> str:
    """A lease id that nobody can guess, from the operating system's randomness."""
    return "lse_" + secrets.token_hex(10)


@dataclass
class Usage:
    """What a lease's run has used so far, kept in memory and stored in the summary at close."""

    requests: int = 0
    local: int = 0
    spent_nusd: int = 0
    cache_savings_nusd: int = 0
    escalations: int = 0
    models: Counter[str] = field(default_factory=lambda: Counter[str]())


@dataclass
class Lease:
    id: str
    app: str
    key_id: str
    max_nusd: int
    created_at: str
    expires_at: str
    max_requests: int | None
    purpose: str | None
    allowed_models: list[str]
    on_exhausted: str
    state: str
    approval_id: str | None = None
    summary: dict[str, Any] | None = None

    @property
    def budget(self) -> Budget:
        # A lease spends whatever its run costs, so fake models count too.
        return Budget(
            id=f"lease:{self.id}",
            scope=f"lease:{self.id}",
            period="lease",
            limit_nusd=self.max_nusd,
            on_hard=self.on_exhausted,
            count_synthetic=True,
        )

    def allows(self, model: str) -> bool:
        return any(fnmatch.fnmatchcase(model, g) for g in self.allowed_models)

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "app": self.app,
            "max_usd": float(nusd_to_usd(self.max_nusd)),
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "max_requests": self.max_requests,
            "purpose": self.purpose,
            "allowed_models": self.allowed_models,
            "on_exhausted": self.on_exhausted,
            "state": self.state,
            "approval_id": self.approval_id,
            "summary": self.summary,
        }


class LeaseError(Exception):
    def __init__(self, code: str, message: str, approval_id: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.approval_id = approval_id


class LeaseStore:
    def __init__(
        self,
        store: GovernanceStore,
        *,
        max_ttl_s: int = 86_400,
        clock: Callable[[], datetime] = _utc_now,
        new_id: Callable[[], str] = new_lease_id,
    ) -> None:
        self.store = store
        self.max_ttl_s = max_ttl_s
        self.clock = clock
        self.new_id = new_id
        self.usage: dict[str, Usage] = {}

    def create(
        self,
        *,
        app: str,
        key_id: str,
        max_usd: float,
        ttl_s: int,
        max_requests: int | None = None,
        purpose: str | None = None,
        allowed_models: list[str] | None = None,
        on_exhausted: str = "local_only",
        approval_id: str | None = None,
    ) -> Lease:
        if ttl_s <= 0 or ttl_s > self.max_ttl_s:
            raise LeaseError("invalid_request", f"ttl_s must be between 1 and {self.max_ttl_s}")
        if max_usd <= 0:
            raise LeaseError("invalid_request", "max_usd must be above zero")
        now = self.clock()
        lease = Lease(
            id=self.new_id(),
            app=app,
            key_id=key_id,
            max_nusd=usd_to_nusd(Decimal(repr(max_usd))),
            created_at=_iso(now),
            expires_at=_iso(now + timedelta(seconds=ttl_s)),
            max_requests=max_requests,
            purpose=purpose,
            allowed_models=allowed_models or ["*"],
            on_exhausted=on_exhausted,
            state="pending_approval" if approval_id else "active",
            approval_id=approval_id,
        )
        with self.store.transaction() as conn:
            conn.execute(
                "INSERT INTO leases (id, app, key_id, max_nusd, created_at, expires_at, max_requests, purpose, "
                "allowed_models_json, on_exhausted, state, approval_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    lease.id,
                    app,
                    key_id,
                    lease.max_nusd,
                    lease.created_at,
                    lease.expires_at,
                    max_requests,
                    purpose,
                    json.dumps(lease.allowed_models),
                    on_exhausted,
                    lease.state,
                    approval_id,
                ),
            )
        self.usage[lease.id] = Usage()
        return lease

    def get(self, lease_id: str) -> Lease | None:
        rows = self.store.query("SELECT * FROM leases WHERE id = ?", (lease_id,))
        if not rows:
            return None
        r = rows[0]
        lease = Lease(
            id=r["id"],
            app=r["app"],
            key_id=r["key_id"],
            max_nusd=int(r["max_nusd"]),
            created_at=r["created_at"],
            expires_at=r["expires_at"],
            max_requests=r["max_requests"],
            purpose=r["purpose"],
            allowed_models=json.loads(r["allowed_models_json"]),
            on_exhausted=r["on_exhausted"],
            state=r["state"],
            approval_id=r["approval_id"],
            summary=json.loads(r["summary_json"]) if r["summary_json"] else None,
        )
        if lease.state == "active" and lease.expires_at <= _iso(self.clock()):
            self._set_state(lease.id, "expired")
            lease.state = "expired"
        return lease

    def _set_state(self, lease_id: str, state: str) -> None:
        with self.store.transaction() as conn:
            conn.execute("UPDATE leases SET state = ? WHERE id = ?", (state, lease_id))

    def activate(self, lease_id: str) -> None:
        """Make a lease usable once the approval it waited for is granted."""
        self._set_state(lease_id, "active")

    def check(self, lease_id: str, *, app: str, key_id: str, model: str | None = None) -> Lease:
        """The lease a request names, if that request may spend from it, else `LeaseError`."""
        lease = self.get(lease_id)
        if lease is None:
            raise LeaseError("not_found", f"lease {lease_id} does not exist")
        if lease.app != app or lease.key_id != key_id:
            raise LeaseError("lease_forbidden", f"lease {lease_id} belongs to another app or key")
        if lease.state == "pending_approval":
            raise LeaseError(
                "lease_pending", f"lease {lease_id} waits for its approval", lease.approval_id
            )
        if lease.state != "active":
            raise LeaseError("lease_inactive", f"lease {lease_id} is {lease.state}")
        usage = self.usage.setdefault(lease_id, Usage())
        if lease.max_requests is not None and usage.requests >= lease.max_requests:
            raise LeaseError(
                "lease_exhausted", f"lease {lease_id} has used its {lease.max_requests} requests"
            )
        if model is not None and not lease.allows(model):
            raise LeaseError("model_not_allowed", f"lease {lease_id} does not allow {model}")
        return lease

    def record(
        self,
        lease_id: str,
        *,
        model: str,
        cost_nusd: int,
        local: bool,
        cache_savings_nusd: int = 0,
        escalated: bool = False,
    ) -> None:
        usage = self.usage.setdefault(lease_id, Usage())
        usage.requests += 1
        usage.local += int(local)
        usage.spent_nusd += max(0, cost_nusd)
        usage.cache_savings_nusd += max(0, cache_savings_nusd)
        usage.escalations += int(escalated)
        usage.models[model] += 1

    def summary(self, lease_id: str) -> dict[str, Any]:
        usage = self.usage.get(lease_id, Usage())
        spent = float(nusd_to_usd(usage.spent_nusd))
        share = usage.local / usage.requests if usage.requests else 0.0
        return {
            "spent_usd": spent,
            "requests": usage.requests,
            "local_share": share,
            "models": dict(usage.models),
            "cache_savings_usd": float(nusd_to_usd(usage.cache_savings_nusd)),
            "escalations": usage.escalations,
            "text": f"${spent:.2f} across {usage.requests} calls, {share:.0%} local",
        }

    def close(self, lease_id: str) -> dict[str, Any]:
        """Close a lease, which frees what it did not spend, and store the summary of its run."""
        summary = self.summary(lease_id)
        with self.store.transaction() as conn:
            conn.execute(
                "UPDATE leases SET state = 'closed', closed_at = ?, summary_json = ? WHERE id = ?",
                (_iso(self.clock()), json.dumps(summary, sort_keys=True), lease_id),
            )
        return summary
