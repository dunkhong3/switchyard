"""Approvals, which make an expensive or unusual call wait for a human (design section 11.3).

Rules are checked after the routing decision. A rule's `when` names
conditions that must all hold, which are `estimated_cost_usd_gt`, `app`,
`model_glob`, `task`, `key_id` and, for a lease rather than a request,
`lease_max_usd_gt`. A matching request gets a pending approval, which a
human approves or denies before it expires, and the mode decides what the
client sees meanwhile. In 'fail_fast' mode it gets 403 `approval_required`
with the approval's ID and sends the request again with that ID, which is
accepted only for the same key and app, an unchanged request fingerprint
and before the approval expires. In 'hold' mode the request waits for the
decision, and in 'degrade' mode the gateway routes to the best model that
triggers no rule. Approving with a standing scope lets later matching
requests through while its caps last. Notifications go to a webhook signed
with HMAC-SHA256 and never carry a link that approves without a login.
"""

from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import hashlib
import hmac
import json
import secrets
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from switchyard.core.config import ApprovalRuleConfig
from switchyard.governance.store import GovernanceStore

RULE_KEYS = frozenset(
    {"estimated_cost_usd_gt", "lease_max_usd_gt", "app", "model_glob", "task", "key_id"}
)
FINAL = frozenset({"denied", "expired", "cancelled", "consumed"})


@dataclass(frozen=True)
class Subject:
    """What a rule is checked against, which is a request or a lease."""

    kind: str
    app: str
    key_id: str
    model: str | None = None
    task: str | None = None
    estimated_cost_usd: float = 0.0
    lease_max_usd: float = 0.0


def rule_matches(rule: ApprovalRuleConfig, subject: Subject) -> bool:
    when = rule.when
    unknown = set(when) - RULE_KEYS
    if unknown:
        raise ValueError(f"approval rule {rule.name} has unknown conditions {sorted(unknown)}")
    if ("lease_max_usd_gt" in when) != (subject.kind == "lease"):
        return False
    for key, value in when.items():
        if key == "estimated_cost_usd_gt" and not subject.estimated_cost_usd > float(value):
            return False
        if key == "lease_max_usd_gt" and not subject.lease_max_usd > float(value):
            return False
        if key == "app" and not fnmatch.fnmatchcase(subject.app, str(value)):
            return False
        if key == "model_glob" and not (
            subject.model and fnmatch.fnmatchcase(subject.model, str(value))
        ):
            return False
        if key == "task" and subject.task != value:
            return False
        if key == "key_id" and subject.key_id != value:
            return False
    return True


def first_match(rules: Sequence[ApprovalRuleConfig], subject: Subject) -> ApprovalRuleConfig | None:
    return next((r for r in rules if rule_matches(r, subject)), None)


@dataclass
class Approval:
    id: str
    created_at: str
    rule: str
    app: str
    key_id: str
    summary: dict[str, Any]
    scope: str
    scope_detail: dict[str, Any]
    fingerprint: str | None
    state: str
    expires_at: str
    decider: str | None = None
    decided_at: str | None = None
    note: str | None = None
    consumed_by: str | None = None
    used_nusd: int = 0

    @classmethod
    def from_row(cls, row: Any) -> Approval:
        return cls(
            id=row["id"],
            created_at=row["created_at"],
            rule=row["rule"],
            app=row["app"],
            key_id=row["key_id"],
            summary=json.loads(row["summary_json"]),
            scope=row["scope"],
            scope_detail=json.loads(row["scope_json"] or "{}"),
            fingerprint=row["fingerprint"],
            state=row["state"],
            expires_at=row["expires_at"],
            decider=row["decider"],
            decided_at=row["decided_at"],
            note=row["note"],
            consumed_by=row["consumed_by"],
            used_nusd=int(row["used_nusd"]),
        )

    def public(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k != "fingerprint"}


class ApprovalRefused(Exception):
    """A request sent with an approval that does not cover it, with the reason why."""

    def __init__(self, reason: str, approval_id: str) -> None:
        super().__init__(f"approval {approval_id} does not cover this request, because {reason}")
        self.reason = reason
        self.approval_id = approval_id


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="microseconds")


def _utc_now() -> datetime:
    return datetime.now(UTC)


class ApprovalStore:
    def __init__(
        self,
        store: GovernanceStore,
        *,
        expiry_s: float = 3600.0,
        clock: Callable[[], datetime] = _utc_now,
        on_decision: Callable[[Approval], None] | None = None,
    ) -> None:
        self.store = store
        self.expiry_s = expiry_s
        self.clock = clock
        self.on_decision = on_decision
        self._events: dict[str, asyncio.Event] = {}

    def create(
        self,
        rule: str,
        subject: Subject,
        *,
        scope: str = "request",
        fingerprint: str | None = None,
        summary: dict[str, Any] | None = None,
    ) -> Approval:
        now = self.clock()
        approval = Approval(
            id="apr_" + secrets.token_hex(10),
            created_at=_iso(now),
            rule=rule,
            app=subject.app,
            key_id=subject.key_id,
            summary=summary
            or {
                "model": subject.model,
                "task": subject.task,
                "estimated_cost_usd": subject.estimated_cost_usd,
            },
            scope=scope,
            scope_detail={},
            fingerprint=fingerprint,
            state="pending",
            expires_at=_iso(now + timedelta(seconds=self.expiry_s)),
        )
        with self.store.transaction() as conn:
            conn.execute(
                "INSERT INTO approvals (id, created_at, rule, app, key_id, summary_json, scope, scope_json, "
                "fingerprint, state, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    approval.id,
                    approval.created_at,
                    rule,
                    approval.app,
                    approval.key_id,
                    json.dumps(approval.summary, sort_keys=True, default=str),
                    scope,
                    "{}",
                    fingerprint,
                    "pending",
                    approval.expires_at,
                ),
            )
        return approval

    def get(self, approval_id: str) -> Approval | None:
        rows = self.store.query("SELECT * FROM approvals WHERE id = ?", (approval_id,))
        if not rows:
            return None
        approval = Approval.from_row(rows[0])
        if approval.state in ("pending", "approved") and approval.expires_at <= _iso(self.clock()):
            self._set(approval.id, "expired")
            approval.state = "expired"
        return approval

    def list(self, state: str | None = None, limit: int = 100) -> list[Approval]:
        sql = (
            "SELECT * FROM approvals"
            + (" WHERE state = ?" if state else "")
            + " ORDER BY created_at DESC LIMIT ?"
        )
        params: tuple[Any, ...] = (state, limit) if state else (limit,)
        return [Approval.from_row(r) for r in self.store.query(sql, params)]

    def pending_count(self) -> int:
        rows = self.store.query("SELECT COUNT(*) FROM approvals WHERE state = 'pending'", ())
        return int(rows[0][0])

    def _set(self, approval_id: str, state: str, **fields: Any) -> None:
        assignments = ", ".join(["state = ?", *(f"{k} = ?" for k in fields)])
        with self.store.transaction() as conn:
            conn.execute(
                f"UPDATE approvals SET {assignments} WHERE id = ?",
                (state, *fields.values(), approval_id),
            )
        event = self._events.get(approval_id)
        if event is not None:
            event.set()

    def decide(
        self,
        approval_id: str,
        *,
        approve: bool,
        decider: str,
        note: str | None = None,
        standing: dict[str, Any] | None = None,
    ) -> Approval:
        """Approve or deny a pending approval, optionally widening an approval into a standing one."""
        approval = self.get(approval_id)
        if approval is None:
            raise KeyError(approval_id)
        if approval.state != "pending":
            raise ValueError(f"approval {approval_id} is {approval.state}, not pending")
        fields: dict[str, Any] = {
            "decider": decider,
            "decided_at": _iso(self.clock()),
            "note": note,
        }
        if approve and standing:
            fields["scope"] = "standing"
            fields["scope_json"] = json.dumps(standing, sort_keys=True)
            if standing.get("until"):
                fields["expires_at"] = str(standing["until"])
        self._set(approval_id, "approved" if approve else "denied", **fields)
        decided = self.get(approval_id)
        assert decided is not None
        if self.on_decision is not None:
            self.on_decision(decided)
        return decided

    def cancel(self, approval_id: str) -> None:
        self._set(approval_id, "cancelled")

    def check_resend(
        self, approval_id: str, *, key_id: str, app: str, fingerprint: str
    ) -> Approval:
        """The approval a re-sent request names, if it covers that request, else `ApprovalRefused`."""
        approval = self.get(approval_id)
        if approval is None:
            raise ApprovalRefused("it does not exist", approval_id)
        if approval.key_id != key_id or approval.app != app:
            raise ApprovalRefused("it was granted to another key or app", approval_id)
        if approval.fingerprint != fingerprint:
            raise ApprovalRefused("the request changed since it was approved", approval_id)
        if approval.state != "approved":
            raise ApprovalRefused(f"it is {approval.state}", approval_id)
        return approval

    def consume(self, approval_id: str, request_id: str) -> None:
        self._set(approval_id, "consumed", consumed_by=request_id)

    def standing_for(self, subject: Subject, cost_nusd: int) -> Approval | None:
        """An approved standing approval whose scope and caps cover this request, which it then draws on."""
        now = _iso(self.clock())
        for approval in self.list("approved", limit=1_000):
            if approval.scope != "standing" or approval.expires_at <= now:
                continue
            s = approval.scope_detail
            if s.get("app") and not fnmatch.fnmatchcase(subject.app, str(s["app"])):
                continue
            if s.get("model_glob") and not (
                subject.model and fnmatch.fnmatchcase(subject.model, str(s["model_glob"]))
            ):
                continue
            if s.get("cap_per_request_nusd") is not None and cost_nusd > int(
                s["cap_per_request_nusd"]
            ):
                continue
            if s.get("total_cap_nusd") is not None and approval.used_nusd + cost_nusd > int(
                s["total_cap_nusd"]
            ):
                continue
            with self.store.transaction() as conn:
                conn.execute(
                    "UPDATE approvals SET used_nusd = used_nusd + ? WHERE id = ?",
                    (cost_nusd, approval.id),
                )
            return approval
        return None

    async def wait(
        self, approval_id: str, timeout_s: float, poll_s: float = 0.25
    ) -> Approval | None:
        """Wait for a decision, which another process may write, until it comes or the time runs out."""
        event = self._events.setdefault(approval_id, asyncio.Event())
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        try:
            while True:
                approval = self.get(approval_id)
                if approval is None or approval.state != "pending":
                    return approval
                left = deadline - loop.time()
                if left <= 0:
                    return approval
                event.clear()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(event.wait(), timeout=min(poll_s, left))
        finally:
            self._events.pop(approval_id, None)


def signature(body: bytes, secret: str) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def notification(approval: Approval, fmt: str, preview: str | None = None) -> dict[str, Any]:
    """The webhook body for a pending approval, which names how to decide it and never links to an approval."""
    cost = approval.summary.get("estimated_cost_usd")
    text = (
        f"Approval {approval.id} is pending for app {approval.app}: rule {approval.rule}, "
        f"model {approval.summary.get('model')}, estimated ${cost}. "
        f"Decide with `switchyard approvals approve {approval.id}` or in the inbox."
    )
    if preview:
        text += f" Prompt starts {preview[:200]!r}."
    if fmt == "slack":
        return {"text": text}
    if fmt == "ntfy":
        return {"topic": "switchyard", "title": "Switchyard approval", "message": text}
    return {"event": "approval.pending", "approval": approval.public(), "text": text}
