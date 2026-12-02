"""Policy versions and the stages that take one to live traffic (design sections 11.5 and 11.6).

A policy's version is the first seven hex characters of the SHA-256 of its
canonical JSON config. Each name has exactly one live version, at most one
canary and any number in shadow, and the registry here keeps those rules.
A shadow version decides alongside the live one without serving, and a
canary serves a share of traffic picked by a hash of the session or request
ID, so the same session stays on the same side. Promotion needs a passing
report for every gate, stored with its hash, which for the first router is
the offline gate alone, because it has no live traffic to shadow or canary,
and with `lifecycle.promotion: manual` it also needs a human's approval.
Rollback puts the previous live version back at once. Every stage change is
written to the audit log.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from switchyard.core.config import versioned
from switchyard.governance.audit import AuditLog
from switchyard.governance.store import GovernanceStore

STAGES = ("draft", "shadow", "canary", "live", "retired")
GATES = ("offline", "shadow", "canary")
SHADOW_MIN_REQUESTS = 500
SHADOW_MIN_DAYS = 3.0


def canonical(config: dict[str, Any]) -> str:
    return json.dumps(config, sort_keys=True)


def version_of(config: dict[str, Any]) -> str:
    """The same version `switchyard.routing.engine.policy_version` gives for a policy config."""
    return hashlib.sha256(canonical(versioned(config)).encode()).hexdigest()[:7]


def report_hash(report: dict[str, Any]) -> str:
    return hashlib.sha256(canonical(report).encode()).hexdigest()


def gate_passed(gate: str, report: dict[str, Any]) -> tuple[bool, str]:
    """Whether a gate report shows its gate passed, with the reason when it did not."""
    if not report.get("passed"):
        return False, f"the {gate} gate report does not pass"
    if gate == "shadow":
        requests = int(report.get("requests", 0))
        days = float(report.get("days", 0.0))
        if requests < SHADOW_MIN_REQUESTS and days < SHADOW_MIN_DAYS:
            return (
                False,
                f"shadow ran {requests} requests over {days:g} days, fewer than 500 or 3 days",
            )
    return True, ""


def in_canary(name: str, unit_id: str, share: float) -> bool:
    """Whether a session or request goes to the canary, the same way every time."""
    digest = hashlib.sha256(f"{name}:{unit_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < share


@dataclass
class PolicyVersion:
    name: str
    version: str
    stage: str
    created_at: str
    author: str
    config: dict[str, Any]
    reports: dict[str, dict[str, Any]]
    approver: str | None = None
    approved_at: str | None = None
    previous_live: str | None = None


class PromotionRefused(Exception):
    pass


def _utc_now() -> datetime:
    return datetime.now(UTC)


class PolicyRegistry:
    def __init__(
        self, store: GovernanceStore, audit: AuditLog, clock: Callable[[], datetime] = _utc_now
    ) -> None:
        self.store = store
        self.audit = audit
        self.clock = clock

    def _now(self) -> str:
        return self.clock().astimezone(UTC).isoformat(timespec="microseconds")

    def _row(self, r: Any) -> PolicyVersion:
        return PolicyVersion(
            name=r["name"],
            version=r["version"],
            stage=r["stage"],
            created_at=r["created_at"],
            author=r["author"],
            config=json.loads(r["config_json"]),
            reports=json.loads(r["gate_reports_json"] or "{}"),
            approver=r["approver"],
            approved_at=r["approved_at"],
            previous_live=r["previous_live"],
        )

    def get(self, name: str, version: str) -> PolicyVersion | None:
        rows = self.store.query(
            "SELECT * FROM policies WHERE name = ? AND version = ?", (name, version)
        )
        return self._row(rows[0]) if rows else None

    def versions(self, name: str | None = None) -> list[PolicyVersion]:
        sql = (
            "SELECT * FROM policies"
            + (" WHERE name = ?" if name else "")
            + " ORDER BY name, created_at"
        )
        return [self._row(r) for r in self.store.query(sql, (name,) if name else ())]

    def at_stage(self, name: str, stage: str) -> list[PolicyVersion]:
        return [v for v in self.versions(name) if v.stage == stage]

    def live(self, name: str) -> PolicyVersion | None:
        found = self.at_stage(name, "live")
        return found[0] if found else None

    def register(
        self, name: str, config: dict[str, Any], author: str, *, stage: str = "draft"
    ) -> PolicyVersion:
        """Record a policy config as a version, which is a no-op for one already known."""
        version = version_of(config)
        existing = self.get(name, version)
        if existing is not None:
            return existing
        if stage == "live" and self.live(name) is not None:
            raise PromotionRefused(f"{name} already has a live version, so promote instead")
        with self.store.transaction() as conn:
            conn.execute(
                "INSERT INTO policies (name, version, stage, created_at, author, config_json, gate_reports_json) "
                "VALUES (?, ?, ?, ?, ?, ?, '{}')",
                (name, version, stage, self._now(), author, canonical(config)),
            )
        self.audit.append(author, "policy.register", f"{name}@{version}", {"stage": stage})
        found = self.get(name, version)
        assert found is not None
        return found

    def _stage(self, name: str, version: str, stage: str, actor: str, **fields: Any) -> None:
        assignments = ", ".join(["stage = ?", *(f"{k} = ?" for k in fields)])
        with self.store.transaction() as conn:
            conn.execute(
                f"UPDATE policies SET {assignments} WHERE name = ? AND version = ?",
                (stage, *fields.values(), name, version),
            )
        self.audit.append(actor, f"policy.{stage}", f"{name}@{version}", fields)

    def _require(self, name: str, version: str) -> PolicyVersion:
        found = self.get(name, version)
        if found is None:
            raise KeyError(f"{name}@{version} is not registered")
        return found

    def shadow(self, name: str, version: str, actor: str) -> None:
        if self._require(name, version).stage in ("live", "retired"):
            raise PromotionRefused(f"{name}@{version} cannot go back to shadow")
        self._stage(name, version, "shadow", actor)

    def canary(self, name: str, version: str, actor: str) -> None:
        """Make a version the canary, sending any earlier canary back to shadow."""
        if self._require(name, version).stage in ("live", "retired"):
            raise PromotionRefused(f"{name}@{version} cannot become a canary")
        for other in self.at_stage(name, "canary"):
            if other.version != version:
                self._stage(name, other.version, "shadow", actor)
        self._stage(name, version, "canary", actor)

    def add_report(
        self, name: str, version: str, gate: str, report: dict[str, Any], actor: str
    ) -> str:
        if gate not in GATES:
            raise ValueError(f"unknown gate {gate!r}")
        found = self._require(name, version)
        digest = report_hash(report)
        found.reports[gate] = {**report, "hash": digest}
        with self.store.transaction() as conn:
            conn.execute(
                "UPDATE policies SET gate_reports_json = ? WHERE name = ? AND version = ?",
                (canonical(found.reports), name, version),
            )
        self.audit.append(
            actor, "policy.report", f"{name}@{version}", {"gate": gate, "hash": digest}
        )
        return digest

    def promote(
        self, name: str, version: str, actor: str, *, manual: bool, approver: str | None = None
    ) -> PolicyVersion:
        """Make a version live, refusing it unless every gate it needs passed and, in manual mode, a human approved."""
        candidate = self._require(name, version)
        current = self.live(name)
        if current is not None and current.version == version:
            return candidate
        needed = ("offline",) if current is None else GATES
        for gate in needed:
            report = candidate.reports.get(gate)
            if report is None:
                raise PromotionRefused(f"{name}@{version} has no {gate} gate report")
            ok, why = gate_passed(gate, report)
            if not ok:
                raise PromotionRefused(why)
        if manual and not approver:
            raise PromotionRefused(
                "promotion is manual, so it needs an approval of scope 'promotion'"
            )
        if current is not None:
            self._stage(name, current.version, "retired", actor)
        self._stage(
            name,
            version,
            "live",
            actor,
            previous_live=current.version if current else None,
            approver=approver,
            approved_at=self._now() if approver else None,
        )
        promoted = self.get(name, version)
        assert promoted is not None
        return promoted

    def rollback(self, name: str, actor: str) -> PolicyVersion:
        """Put the previous live version back at once."""
        current = self.live(name)
        if current is None or current.previous_live is None:
            raise PromotionRefused(f"{name} has no earlier live version to roll back to")
        self._stage(name, current.version, "retired", actor)
        self._stage(name, current.previous_live, "live", actor)
        back = self.get(name, current.previous_live)
        assert back is not None
        return back
