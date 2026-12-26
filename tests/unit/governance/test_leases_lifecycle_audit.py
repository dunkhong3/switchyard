"""Leases, policy stages, the audit chain and pacing (design sections 8.6, 11.4 to 11.7)."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from switchyard.core.config import PolicyConfig
from switchyard.evals.inprocess import smoke_config
from switchyard.execution.governance import Governance
from switchyard.governance.audit import GENESIS, AuditLog
from switchyard.governance.leases import LeaseError, LeaseStore
from switchyard.governance.lifecycle import (
    PolicyRegistry,
    PromotionRefused,
    gate_passed,
    in_canary,
    version_of,
)
from switchyard.governance.pacing import Pacer, linear_share, pace
from switchyard.governance.store import GovernanceStore


def test_lease_ids_are_random_unless_a_maker_is_given() -> None:
    first = LeaseStore(GovernanceStore()).create(app="a", key_id="k", max_usd=1.0, ttl_s=60)
    second = LeaseStore(GovernanceStore()).create(app="a", key_id="k", max_usd=1.0, ttl_s=60)
    assert first.id.startswith("lse_")
    assert len(first.id) == len("lse_") + 20
    assert first.id != second.id
    made = iter(["lse_one", "lse_two"])
    store = LeaseStore(GovernanceStore(), new_id=lambda: next(made))
    assert store.create(app="a", key_id="k", max_usd=1.0, ttl_s=60).id == "lse_one"


def test_a_lease_checks_its_owner_models_and_requests() -> None:
    now = [datetime(2026, 12, 1, tzinfo=UTC)]
    store = LeaseStore(GovernanceStore(), clock=lambda: now[0])
    lease = store.create(
        app="agents", key_id="k1", max_usd=0.5, ttl_s=600, max_requests=2, allowed_models=["fake/*"]
    )
    assert lease.state == "active"
    assert lease.budget.limit_nusd == 500_000_000
    assert store.check(lease.id, app="agents", key_id="k1", model="fake/small").id == lease.id
    for code, kwargs in (
        ("lease_forbidden", {"app": "other", "key_id": "k1"}),
        ("lease_forbidden", {"app": "agents", "key_id": "k2"}),
        ("model_not_allowed", {"app": "agents", "key_id": "k1", "model": "openai/x"}),
    ):
        with pytest.raises(LeaseError) as info:
            store.check(lease.id, **kwargs)  # type: ignore[arg-type]
        assert info.value.code == code
    store.record(lease.id, model="fake/small", cost_nusd=0, local=True)
    store.record(
        lease.id,
        model="fake/large",
        cost_nusd=420_000_000,
        local=False,
        cache_savings_nusd=5,
        escalated=True,
    )
    with pytest.raises(LeaseError) as info:
        store.check(lease.id, app="agents", key_id="k1")
    assert info.value.code == "lease_exhausted"
    summary = store.close(lease.id)
    assert summary["text"] == "$0.42 across 2 calls, 50% local"
    assert summary["models"] == {"fake/small": 1, "fake/large": 1}
    assert summary["escalations"] == 1
    closed = store.get(lease.id)
    assert closed is not None
    assert closed.state == "closed"
    assert closed.summary == summary
    with pytest.raises(LeaseError) as info:
        store.check(lease.id, app="agents", key_id="k1")
    assert info.value.code == "lease_inactive"
    later = store.create(app="agents", key_id="k1", max_usd=1.0, ttl_s=60)
    now[0] += timedelta(seconds=61)
    assert store.get(later.id).state == "expired"  # type: ignore[union-attr]
    pending = store.create(app="agents", key_id="k1", max_usd=9.0, ttl_s=60, approval_id="apr_1")
    with pytest.raises(LeaseError) as info:
        store.check(pending.id, app="agents", key_id="k1")
    assert (info.value.code, info.value.approval_id) == ("lease_pending", "apr_1")
    store.activate(pending.id)
    assert store.get(pending.id).state == "active"  # type: ignore[union-attr]
    for bad in (
        {"ttl_s": 0, "max_usd": 1.0},
        {"ttl_s": 100_000, "max_usd": 1.0},
        {"ttl_s": 10, "max_usd": 0.0},
    ):
        with pytest.raises(LeaseError):
            store.create(app="a", key_id="k", **bad)  # type: ignore[arg-type]
    assert store.get("lse_missing") is None
    with pytest.raises(LeaseError) as info:
        store.check("lse_missing", app="a", key_id="k")
    assert info.value.code == "not_found"
    assert store.summary("lse_unused")["text"] == "$0.00 across 0 calls, 0% local"


def registry() -> tuple[PolicyRegistry, AuditLog]:
    store = GovernanceStore()
    audit = AuditLog(store)
    return PolicyRegistry(store, audit), audit


PASS = {"passed": True}


def test_a_first_router_is_promoted_on_the_offline_gate_alone() -> None:
    reg, _ = registry()
    v1 = reg.register("balanced", {"type": "utility", "lambda": 40}, "human:cli")
    assert v1.stage == "draft"
    assert v1.version == version_of({"type": "utility", "lambda": 40})
    assert reg.register("balanced", {"type": "utility", "lambda": 40}, "x").version == v1.version
    with pytest.raises(PromotionRefused, match="no offline gate report"):
        reg.promote("balanced", v1.version, "x", manual=False)
    reg.add_report("balanced", v1.version, "offline", {"passed": False}, "x")
    with pytest.raises(PromotionRefused, match="does not pass"):
        reg.promote("balanced", v1.version, "x", manual=False)
    reg.add_report("balanced", v1.version, "offline", PASS, "x")
    with pytest.raises(PromotionRefused, match="manual"):
        reg.promote("balanced", v1.version, "x", manual=True)
    live = reg.promote("balanced", v1.version, "x", manual=True, approver="human:alex")
    assert (live.stage, live.approver) == ("live", "human:alex")
    assert reg.promote("balanced", v1.version, "x", manual=False).stage == "live"
    with pytest.raises(ValueError):
        reg.add_report("balanced", v1.version, "vibes", PASS, "x")
    with pytest.raises(KeyError):
        reg.shadow("balanced", "nope", "x")


def test_later_versions_need_every_gate_and_roll_back_at_once() -> None:
    reg, audit = registry()
    v1 = reg.register("balanced", {"lambda": 40}, "config", stage="live")
    with pytest.raises(PromotionRefused, match="already has a live"):
        reg.register("balanced", {"lambda": 41}, "config", stage="live")
    v2 = reg.register("balanced", {"lambda": 80}, "x")
    reg.shadow("balanced", v2.version, "x")
    v3 = reg.register("balanced", {"lambda": 120}, "x")
    reg.canary("balanced", v3.version, "x")
    reg.canary("balanced", v2.version, "x")
    assert [v.version for v in reg.at_stage("balanced", "canary")] == [v2.version]
    assert [v.version for v in reg.at_stage("balanced", "shadow")] == [v3.version]
    reg.add_report("balanced", v2.version, "offline", PASS, "x")
    with pytest.raises(PromotionRefused, match="no shadow gate report"):
        reg.promote("balanced", v2.version, "x", manual=False)
    reg.add_report(
        "balanced", v2.version, "shadow", {"passed": True, "requests": 120, "days": 1}, "x"
    )
    with pytest.raises(PromotionRefused, match="fewer than 500"):
        reg.promote("balanced", v2.version, "x", manual=False)
    reg.add_report(
        "balanced", v2.version, "shadow", {"passed": True, "requests": 600, "days": 1}, "x"
    )
    reg.add_report("balanced", v2.version, "canary", PASS, "x")
    promoted = reg.promote("balanced", v2.version, "x", manual=False)
    assert (promoted.stage, promoted.previous_live) == ("live", v1.version)
    assert reg.get("balanced", v1.version).stage == "retired"  # type: ignore[union-attr]
    with pytest.raises(PromotionRefused):
        reg.canary("balanced", v1.version, "x")
    with pytest.raises(PromotionRefused):
        reg.shadow("balanced", v2.version, "x")
    back = reg.rollback("balanced", "x")
    assert back.version == v1.version
    live = reg.live("balanced")
    assert live is not None
    assert live.version == v1.version
    with pytest.raises(PromotionRefused, match="no earlier"):
        reg.rollback("balanced", "x")
    with pytest.raises(PromotionRefused, match="no earlier"):
        reg.rollback("missing", "x")
    actions = [r["action"] for r in reversed(audit.rows(100))]
    # Registering v1 as live is a registration, then promotion and rollback each change the live version.
    assert actions.count("policy.live") == 2
    assert "policy.retired" in actions
    assert audit.verify() is None


def test_canary_assignment_is_stable_and_near_its_share() -> None:
    picked = [in_canary("balanced", f"session-{i}", 0.10) for i in range(5_000)]
    assert in_canary("balanced", "session-7", 0.10) == picked[7]
    assert 0.08 < sum(picked) / len(picked) < 0.12
    assert not any(in_canary("balanced", f"s{i}", 0.0) for i in range(100))
    assert gate_passed("shadow", {"passed": True, "requests": 10, "days": 3.5}) == (True, "")


def test_the_audit_chain_finds_a_tampered_row(tmp_path: Path) -> None:
    store = GovernanceStore()
    audit = AuditLog(store, clock=lambda: datetime(2026, 12, 1, tzinfo=UTC))
    assert audit.head() == (0, GENESIS)
    for i in range(5):
        audit.append("human:cli", "budget.limit", f"b{i}", {"to": i})
    assert audit.verify() is None
    seq, head = audit.head()
    assert seq == 5
    line = audit.anchor(tmp_path / "anchor.txt")
    assert line == f"2026-12-01 5 {head}"
    store.conn.execute("UPDATE audit_log SET details_json = '{\"to\": 99}' WHERE seq = 3")
    assert audit.verify() == 3
    store.conn.execute("UPDATE audit_log SET details_json = '{\"to\": 2}' WHERE seq = 3")
    assert audit.verify() is None
    store.conn.execute("DELETE FROM audit_log WHERE seq = 2")
    assert audit.verify() == 3


def test_pacing_raises_lambda_when_ahead_of_plan_and_lowers_it_when_behind() -> None:
    # Half the budget spent at a quarter of the period is 25 points ahead,
    # so lambda grows by e^(2 x 0.25).
    assert pace(40.0, 50.0, 100.0, 0.25, eta=2.0) == pytest.approx(40.0 * math.exp(0.5))
    assert pace(40.0, 10.0, 100.0, 0.5, eta=2.0) == pytest.approx(40.0 * math.exp(-0.8))
    # The default gain is 0.5, so the same lead moves lambda by e^(0.5 x 0.25).
    assert pace(40.0, 50.0, 100.0, 0.25) == pytest.approx(40.0 * math.exp(0.125))
    assert pace(40.0, 1e9, 100.0, 0.0) == 100_000.0
    assert pace(40.0, 0.0, 100.0, 1.0, lam_min=30.0) == 30.0
    assert pace(40.0, 5.0, 0.0, 0.5) == 40.0
    start = datetime(2026, 12, 1, tzinfo=UTC)
    assert linear_share(start + timedelta(days=1), start, start + timedelta(days=4)) == 0.25
    assert linear_share(start, start, start) == 1.0
    pacer = Pacer()
    assert pacer.lambda_for("agents", 40.0) == 40.0
    assert pacer.update("agents", 40.0, 50.0, 100.0, 0.25, soft=False) == pytest.approx(
        40.0 * math.exp(0.125)
    )
    soft = pacer.update("agents", 40.0, 50.0, 100.0, 0.5, soft=True)
    assert soft == pytest.approx(1.5 * pacer.lambdas["agents"])


def test_the_gateway_paces_with_the_configured_settings(tmp_path: Path) -> None:
    # Regression: the config's pacing section was never read, so the gain stayed 0.5 and the
    # soft-limit multiplier 2, whatever the config said.
    cfg = smoke_config(tmp_path / "cfg")
    pacing = cfg.pacing.model_copy(update={"eta": 2.0, "soft_lambda_multiplier": 3.0})
    gov = Governance(cfg.model_copy(update={"pacing": pacing}), tmp_path / "ledger.sqlite")
    try:
        lam = gov.pacer.update("agents", 40.0, 50.0, 100.0, 0.25, soft=False)
        assert lam == pytest.approx(40.0 * math.exp(2.0 * 0.25))
        soft = gov.pacer.update("agents", 40.0, 50.0, 100.0, 0.25, soft=True)
        assert soft == pytest.approx(3.0 * gov.pacer.lambdas["agents"])
    finally:
        gov.close()


def test_an_app_is_paced_from_the_policy_it_inherits(tmp_path: Path) -> None:
    # Regression: an app without a policy of its own was paced from the lambda of 'balanced',
    # whatever policy `apps.default` gave it.
    cfg = smoke_config(tmp_path / "cfg")
    careful = PolicyConfig.model_validate({"type": "utility", "lambda": {"init": 90.0}})
    apps = {**cfg.apps, "default": {**cfg.apps["default"], "policy": "careful"}, "agents": {}}
    policies = {**cfg.policies, "careful": careful}
    gov = Governance(
        cfg.model_copy(update={"apps": apps, "policies": policies}), tmp_path / "ledger.sqlite"
    )
    try:
        assert gov.lambda_for("agents") == gov.lambda_for("default") == 90.0
    finally:
        gov.close()


def test_a_traffic_curve_shapes_the_expected_share() -> None:
    from switchyard.governance.pacing import curve_share, hourly_curve

    start = datetime(2026, 12, 1, tzinfo=UTC)
    end = start + timedelta(days=1)
    curve = [1.0] * 24
    curve[12] = 3.0
    # 26 units of traffic a day, 12 of them before noon and 15 before one.
    assert curve_share(start + timedelta(hours=12), start, end, curve) == pytest.approx(12 / 26)
    assert curve_share(start + timedelta(hours=13), start, end, curve) == pytest.approx(15 / 26)
    assert curve_share(start + timedelta(hours=12, minutes=30), start, end, curve) == pytest.approx(
        13.5 / 26
    )
    assert curve_share(start + timedelta(hours=6), start, end, []) == 0.25
    assert curve_share(end + timedelta(hours=1), start, end, curve) == 1.0
    week = [0.0] * 168
    week[0] = 1.0
    week[24] = 1.0
    monday = datetime(2026, 11, 30, tzinfo=UTC)
    assert curve_share(monday + timedelta(hours=1), monday, monday + timedelta(days=7), week) == 0.5
    arrivals = [monday + timedelta(hours=h) for h in (0, 0, 5, 29)]
    assert hourly_curve(arrivals)[:6] == [2.0, 0.0, 0.0, 0.0, 0.0, 2.0]
    weekly = hourly_curve(arrivals, hours=168)
    assert (weekly[0], weekly[5], weekly[29]) == (2.0, 1.0, 1.0)
