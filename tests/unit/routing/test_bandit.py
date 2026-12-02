"""The `lin_ts` bandit (M15, design section 7.9)."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np

from support.requests import request, user
from support.routing import candidate, decision_input, router
from switchyard.core.config import PolicyConfig
from switchyard.core.rng import request_rng
from switchyard.core.snapshot import Snapshot
from switchyard.routing import bandit
from switchyard.routing.bandit import DRAWS, LinTS
from switchyard.sim.bandit import run, world

SNAP = Snapshot(taken_at="2026-12-02T00:00:00Z", lambda_=40.0, mu=0.5)


def trained(models: list[str], best: str, version: str = "v1") -> LinTS:
    """A posterior that has seen many rows where `best` earned 0.3 more than the rest."""
    model = LinTS.empty(version)
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(400):
        x = model.features("extract", 500, 100, None)
        for m in models:
            rows.append((m, x, (0.3 if m == best else 0.0) + rng.normal(0, 0.05)))
    model.update(rows)
    return model


def test_a_posterior_survives_a_round_trip_through_its_file(tmp_path: Path) -> None:
    model = trained(["a", "b"], "b")
    model.save(tmp_path)
    again = bandit.load(tmp_path, "v1")
    assert again is not None
    x = model.features("extract", 500, 100, None)
    assert np.allclose(again.arm("b").mean() @ x, model.arm("b").mean() @ x)
    assert bandit.load(tmp_path, "missing") is None


def test_thompson_sampling_logs_the_share_of_draws_as_its_propensity() -> None:
    model = trained(["a", "b"], "b")
    x = model.features("extract", 500, 100, None)
    found = model.choose(["a", "b"], {"a": 0.5, "b": 0.5}, x, random.Random(1))
    assert found["chosen"] == "b"
    assert found["greedy"] == "b"
    assert found["propensity"] == max(found["shares"]["b"], 1 / DRAWS)
    assert abs(sum(found["shares"].values()) - 1.0) < 1e-9
    again = model.choose(["a", "b"], {"a": 0.5, "b": 0.5}, x, random.Random(1))
    assert again == found
    # An untrained posterior is unsure, so both models get a real share of the draws.
    fresh = LinTS.empty("v0").choose(["a", "b"], {"a": 0.5, "b": 0.5}, x, random.Random(2))
    assert min(fresh["shares"].values()) > 0.2


def test_the_engine_samples_from_a_policys_posterior_and_ranks_like_its_base_without_one(
    tmp_path: Path,
) -> None:
    cands = [
        candidate(
            "fake/one",
            input_per_mtok=0.1,
            output_per_mtok=0.2,
            tiers=[],
            quality_prior={"default": 0.9},
        ),
        candidate(
            "fake/two",
            input_per_mtok=0.1,
            output_per_mtok=0.2,
            tiers=[],
            quality_prior={"default": 0.9},
        ),
    ]
    r = router(cands)
    r.bandit_root = tmp_path
    trained(["fake/one", "fake/two"], "fake/two", "v7").save(tmp_path / "learner")
    base = PolicyConfig(type="utility")
    req = request(user("Extract the date.")).model_copy(update={"request_id": "req-9"})
    for posterior, expect_bandit in ((None, False), ("v7", True)):
        policy = PolicyConfig(type="bandit", base="balanced", posterior=posterior)
        inp = decision_input(
            req, cands, policy=policy, policy_name="learner", policies={"balanced": base}
        )
        d = r.decide(inp, SNAP, request_rng(req.request_id, 7))
        exploration = d.trace["exploration"]
        if expect_bandit:
            assert exploration["bandit"] == "lin_ts@v7"
            assert d.model == "fake/two"
            assert d.propensity == max(exploration["shares"]["fake/two"], 1 / DRAWS)
        else:
            assert "bandit" not in exploration
            assert d.propensity == 1.0


def test_the_bandit_has_less_regret_than_epsilon_greedy_over_50000_requests() -> None:
    w = world(0)
    ts = run(w, 50_000, 0, policy="lin_ts")
    eg = run(w, 50_000, 0, policy="epsilon_greedy", epsilon=0.05)
    assert ts["regret"] < eg["regret"]
