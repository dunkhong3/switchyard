"""Approval rules, states and standing approvals (design section 11.3)."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
from datetime import UTC, datetime, timedelta

import pytest

from switchyard.core.config import ApprovalRuleConfig
from switchyard.governance.approvals import (
    ApprovalRefused,
    ApprovalStore,
    Subject,
    first_match,
    notification,
    rule_matches,
    signature,
)
from switchyard.governance.store import GovernanceStore

REQ = Subject("request", "trading", "k1", "anthropic/claude-opus-5-5", "reason", 0.80)


def rule(name: str, **when: object) -> ApprovalRuleConfig:
    return ApprovalRuleConfig(name=name, when=dict(when))


def test_rules_match_on_every_condition_they_name() -> None:
    assert rule_matches(rule("cost", estimated_cost_usd_gt=0.5), REQ)
    assert not rule_matches(rule("cost", estimated_cost_usd_gt=0.9), REQ)
    assert rule_matches(rule("opus", app="trading", model_glob="anthropic/claude-opus-*"), REQ)
    assert not rule_matches(rule("opus", app="eval", model_glob="anthropic/claude-opus-*"), REQ)
    assert not rule_matches(rule("glob", model_glob="openai/*"), REQ)
    assert not rule_matches(rule("glob", model_glob="*"), Subject("request", "a", "k"))
    assert rule_matches(rule("task", task="reason", key_id="k1"), REQ)
    assert not rule_matches(rule("task", task="extract"), REQ)
    assert not rule_matches(rule("key", key_id="k2"), REQ)
    lease = Subject("lease", "agents", "k1", lease_max_usd=8.0)
    assert rule_matches(rule("big-lease", lease_max_usd_gt=5.0), lease)
    assert not rule_matches(rule("big-lease", lease_max_usd_gt=10.0), lease)
    # A lease rule never fires on a request, nor a request rule on a lease.
    assert not rule_matches(rule("big-lease", lease_max_usd_gt=0.0), REQ)
    assert not rule_matches(rule("cost", estimated_cost_usd_gt=0.0), lease)
    with pytest.raises(ValueError, match="unknown conditions"):
        rule_matches(rule("bad", colour="red"), REQ)
    rules = [rule("a", estimated_cost_usd_gt=5.0), rule("b", estimated_cost_usd_gt=0.1)]
    found = first_match(rules, REQ)
    assert found is not None
    assert found.name == "b"
    assert first_match(rules[:1], REQ) is None


def test_an_approval_moves_through_its_states() -> None:
    store = ApprovalStore(GovernanceStore())
    pending = store.create("cost", REQ, fingerprint="fp1")
    assert pending.state == "pending"
    assert store.list("pending")[0].id == pending.id
    with pytest.raises(ApprovalRefused, match="pending"):
        store.check_resend(pending.id, key_id="k1", app="trading", fingerprint="fp1")
    approved = store.decide(pending.id, approve=True, decider="human:cli", note="fine")
    assert (approved.state, approved.decider, approved.note) == ("approved", "human:cli", "fine")
    with pytest.raises(ValueError, match="approved, not pending"):
        store.decide(pending.id, approve=False, decider="x")
    assert (
        store.check_resend(pending.id, key_id="k1", app="trading", fingerprint="fp1").id
        == pending.id
    )
    with pytest.raises(ApprovalRefused, match="changed"):
        store.check_resend(pending.id, key_id="k1", app="trading", fingerprint="fp2")
    with pytest.raises(ApprovalRefused, match="another key"):
        store.check_resend(pending.id, key_id="k2", app="trading", fingerprint="fp1")
    store.consume(pending.id, "req-9")
    consumed = store.get(pending.id)
    assert consumed is not None
    assert (consumed.state, consumed.consumed_by) == ("consumed", "req-9")
    with pytest.raises(ApprovalRefused, match="consumed"):
        store.check_resend(pending.id, key_id="k1", app="trading", fingerprint="fp1")
    with pytest.raises(ApprovalRefused, match="does not exist"):
        store.check_resend("apr_missing", key_id="k1", app="trading", fingerprint="fp1")
    with pytest.raises(KeyError):
        store.decide("apr_missing", approve=True, decider="x")
    denied = store.create("cost", REQ)
    assert store.decide(denied.id, approve=False, decider="x").state == "denied"
    cancelled = store.create("cost", REQ)
    store.cancel(cancelled.id)
    assert store.get(cancelled.id).state == "cancelled"  # type: ignore[union-attr]
    assert "fingerprint" not in approved.public()


def test_an_approval_expires() -> None:
    now = [datetime(2026, 12, 1, tzinfo=UTC)]
    decisions: list[str] = []
    store = ApprovalStore(
        GovernanceStore(),
        expiry_s=60,
        clock=lambda: now[0],
        on_decision=lambda a: decisions.append(a.state),
    )
    approval = store.create("cost", REQ, fingerprint="fp")
    store.decide(approval.id, approve=True, decider="x")
    assert decisions == ["approved"]
    now[0] += timedelta(seconds=61)
    assert store.get(approval.id).state == "expired"  # type: ignore[union-attr]
    with pytest.raises(ApprovalRefused, match="expired"):
        store.check_resend(approval.id, key_id="k1", app="trading", fingerprint="fp")


def test_a_standing_approval_covers_later_requests_while_its_caps_last() -> None:
    store = ApprovalStore(GovernanceStore())
    approval = store.create("cost", REQ)
    standing = {
        "app": "trading",
        "model_glob": "anthropic/*",
        "cap_per_request_nusd": 1_000,
        "total_cap_nusd": 2_500,
    }
    store.decide(approval.id, approve=True, decider="x", standing=standing)
    assert store.get(approval.id).scope == "standing"  # type: ignore[union-attr]
    assert store.standing_for(REQ, 1_000) is not None
    assert store.standing_for(REQ, 1_001) is None
    assert store.standing_for(Subject("request", "eval", "k1", "anthropic/x"), 10) is None
    assert store.standing_for(Subject("request", "trading", "k1", "openai/x"), 10) is None
    assert store.standing_for(REQ, 1_000) is not None
    # 2,000 of 2,500 are used, so a third call of 1,000 no longer fits.
    assert store.standing_for(REQ, 1_000) is None
    dated = store.create("cost", REQ)
    store.decide(
        dated.id, approve=True, decider="x", standing={"until": "2000-01-01T00:00:00+00:00"}
    )
    # 600 more would pass the first approval's total cap, and the second one has ended.
    assert store.standing_for(REQ, 600) is None


async def test_waiting_for_a_decision_returns_when_it_comes_or_the_time_runs_out() -> None:
    store = ApprovalStore(GovernanceStore())
    approval = store.create("cost", REQ)

    async def approve_soon() -> None:
        await asyncio.sleep(0.05)
        store.decide(approval.id, approve=True, decider="x")

    task = asyncio.create_task(approve_soon())
    decided = await store.wait(approval.id, timeout_s=5)
    await task
    assert decided is not None
    assert decided.state == "approved"
    slow = store.create("cost", REQ)
    left = await store.wait(slow.id, timeout_s=0.05, poll_s=0.01)
    assert left is not None
    assert left.state == "pending"
    assert await store.wait("apr_missing", 0.01) is None


def test_notifications_are_signed_and_carry_no_approving_link() -> None:
    store = ApprovalStore(GovernanceStore())
    approval = store.create("cost", REQ)
    body = b'{"x": 1}'
    expected = hmac.new(b"secret", body, hashlib.sha256).hexdigest()
    assert signature(body, "secret") == f"sha256={expected}"
    for fmt, key in (("slack", "text"), ("ntfy", "message"), ("generic", "text")):
        text = notification(approval, fmt, preview="Buy 100 shares of" * 30)[key]
        assert approval.id in text
        assert "http" not in text
    assert len(notification(approval, "slack", preview="x" * 500)["text"]) < 500
