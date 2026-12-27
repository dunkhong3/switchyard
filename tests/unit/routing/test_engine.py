from __future__ import annotations

import os
import statistics
import time
from pathlib import Path
from typing import Any

import pytest

from support.requests import request, user
from support.routing import candidate, decision_input, router
from switchyard.core.config import PolicyConfig, RuleConfig, ServingConfig
from switchyard.core.errors import NoFeasibleModel, QualityFloorUnmet
from switchyard.core.snapshot import BackendState, Snapshot
from switchyard.core.types import GenerationParams, ReasoningConfig
from switchyard.routing.constraints import Limits
from switchyard.routing.engine import Router
from switchyard.routing.features import prompt_family
from switchyard.routing.predictors.base import LabelStats, QualityEstimate
from switchyard.routing.tasks import TaskClassifier
from switchyard.routing.trace import render_explain, trace_hash

GOLDEN = Path(__file__).resolve().parents[2] / "fixtures" / "explain"
SNAP = Snapshot(taken_at="2026-11-30T00:00:00Z", lambda_=40.0, mu=0.5)


def fleet() -> list[Any]:
    return [
        candidate(
            "fake/local-small",
            local=True,
            input_per_mtok=0.0,
            output_per_mtok=0.0,
            tiers=[],
            quality_prior={"default": 0.70},
        ),
        candidate(
            "fake/api-mini",
            input_per_mtok=0.1,
            output_per_mtok=0.5,
            tiers=[],
            quality_prior={"default": 0.80},
        ),
        candidate(
            "fake/api-pro",
            input_per_mtok=3.0,
            output_per_mtok=15.0,
            quality_prior={"default": 0.93},
        ),
    ]


def labelled(cands: list[Any], rates: dict[str, float], n: int = 200) -> LabelStats:
    """Enough labels per model that the lower bound sits close to the rate."""
    stats = LabelStats()
    for c in cands:
        hits = round(rates[c.model] * n)
        for i in range(n):
            stats.add(model=c.model, task="qa", family=None, label=1.0 if i < hits else 0.0)
    return stats


def test_replaying_a_request_and_snapshot_gives_the_same_trace_hash() -> None:
    cands = fleet()
    req = request(user("What is the capital of France?"))
    first = router(cands).decide(decision_input(req, cands), SNAP)
    again = router(cands).decide(decision_input(req, cands), Snapshot.from_dict(SNAP.as_dict()))
    assert first.trace_hash == again.trace_hash == trace_hash(again.trace)
    assert first.snapshot_hash == again.snapshot_hash
    tripped = Snapshot(
        taken_at=SNAP.taken_at,
        backends={Snapshot.backend_key("p1", "fake/api-pro"): BackendState(breaker="open")},
    )
    other = router(cands).decide(decision_input(req, cands), tripped)
    assert other.trace_hash != first.trace_hash
    assert other.eliminated == {"fake/api-pro": "unhealthy"}


def test_the_trace_has_every_part_of_design_section_7_10() -> None:
    cands = fleet()
    decision = router(cands).decide(decision_input(request(user("What is 2+2?")), cands), SNAP)
    trace = decision.trace
    for key in (
        "request_id",
        "policy",
        "router",
        "snapshot",
        "features",
        "candidates",
        "plan",
        "exploration",
        "transforms",
        "reasons",
        "decided_in_us",
        "decided_cpu_us",
    ):
        assert key in trace, key
    assert trace["plan"]["model"] == decision.model
    assert [c["model"] for c in trace["candidates"]] == [c.model for c in cands]
    assert sum(1 for c in trace["candidates"] if c.get("chosen")) == 1
    assert decision.policy_label.startswith("balanced@")
    assert decision.router_label == "prior@catalog"


def test_utility_moves_from_quality_to_price_as_lambda_grows() -> None:
    cands = fleet()
    stats = labelled(cands, {"fake/local-small": 0.70, "fake/api-mini": 0.90, "fake/api-pro": 0.97})
    req = request(user("What is the capital of France?"))
    picks = {}
    for lam in (0.1, 40.0, 5_000.0):
        snap = Snapshot(taken_at=SNAP.taken_at, lambda_=lam, mu=0.0)
        inp = decision_input(req, cands, floor=0.6, task_hint="qa")
        picks[lam] = router(cands, stats).decide(inp, snap).model
    # Quality wins when money is cheap, the good-enough mini model in the middle,
    # and the free local model once any price outweighs the quality gap.
    assert picks == {0.1: "fake/api-pro", 40.0: "fake/api-mini", 5_000.0: "fake/local-small"}


def test_the_reference_model_sets_the_floor() -> None:
    cands = fleet()
    stats = labelled(cands, {"fake/local-small": 0.70, "fake/api-mini": 0.90, "fake/api-pro": 0.97})
    inp = decision_input(
        request(user("hi")),
        cands,
        reference_model="fake/api-pro",
        quality_margin=0.02,
        task_hint="qa",
    )
    decision = router(cands, stats).decide(inp, SNAP)
    assert decision.trace["floor"]["source"] == "reference"
    assert decision.trace["floor"]["value"] == pytest.approx(0.95, abs=0.01)
    # Only the reference itself is within 0.02 of its own predicted quality.
    assert decision.model == "fake/api-pro"


OWN = ServingConfig(proof="own", start=0.80)
ECONOMY = PolicyConfig(type="economy")


def test_a_role_starts_with_the_cheapest_likely_model_and_moves_to_a_proved_one() -> None:
    """Regression test, since no guess meets the default floor by itself, so a new install sent
    every session to the model with the highest one, which is the dearest, and only that model
    ever earned a label."""
    cands = fleet()
    req = request(user("What is the capital of France?"))
    asks = {"policy": ECONOMY, "task_hint": "qa"}
    first = router(cands).decide(decision_input(req, cands, **asks), SNAP)
    assert (first.model, first.degraded) == ("fake/api-pro", "floor_unmet")
    new = router(cands).decide(decision_input(req, cands, serving=OWN, **asks), SNAP)
    assert (new.model, new.degraded) == ("fake/api-mini", "floor_unproved")
    assert new.trace["reasons"] == ["cheapest_meeting_floor", "floor_likely"]
    assert not any(c.get("meets_floor") for c in new.trace["candidates"])
    # Ten sessions of the role that the free model solved prove it, but not to another role.
    stats = LabelStats()
    for n in range(10):
        role = prompt_family(req)
        stats.add(model="fake/local-small", task="qa", family=role, label=1.0, session=f"s{n}")
    proved = router(cands, stats).decide(decision_input(req, cands, serving=OWN, **asks), SNAP)
    assert (proved.model, proved.degraded) == ("fake/local-small", None)
    assert [c["model"] for c in proved.trace["candidates"] if c.get("meets_floor")] == [
        "fake/local-small"
    ]
    other = request(user("What is the capital of France?"), system="You are a returns desk.")
    elsewhere = router(cands, stats).decide(decision_input(other, cands, serving=OWN, **asks), SNAP)
    assert elsewhere.degraded == "floor_unproved"


@pytest.mark.parametrize(
    ("floor", "model"),
    # Within 0.05 of its floor, the start is 0.80 for the first two, then 0.65 and 0.90.
    [
        (0.75, "fake/api-mini"),
        (0.85, "fake/api-mini"),
        (0.60, "fake/local-small"),
        (0.95, "fake/api-pro"),
    ],
)
def test_where_a_role_starts_moves_with_the_floor(floor: float, model: str) -> None:
    cands = fleet()
    inp = decision_input(request(user("hi")), cands, policy=ECONOMY, floor=floor, serving=OWN)
    assert router(cands).decide(inp, SNAP).model == model


def test_a_strict_floor_is_as_strict_as_before() -> None:
    cands = fleet()
    asks = {"policy": ECONOMY, "serving": OWN, "floor_strict": True}
    with pytest.raises(QualityFloorUnmet):
        router(cands).decide(decision_input(request(), cands, floor=0.85, **asks), SNAP)
    # A guess whose lower bound meets a strict floor serves, because a role with no label yet
    # would otherwise be refused for ever.
    assert router(cands).decide(decision_input(request(), cands, floor=0.60, **asks), SNAP).model


def test_beside_a_reference_a_role_starts_with_a_model_as_good() -> None:
    cands = fleet()
    asks = {"policy": ECONOMY, "reference_model": "fake/api-mini", "quality_margin": 0.02}
    before = router(cands).decide(decision_input(request(), cands, **asks), SNAP)
    assert before.model == "fake/api-pro"
    now = router(cands).decide(decision_input(request(), cands, serving=OWN, **asks), SNAP)
    # The free model's guess of 0.70 is under the reference's 0.80 less the margin.
    assert now.model == "fake/api-mini"


def role_of(req: Any, **solved: tuple[int, int]) -> LabelStats:
    """The role's own record, as the sessions that each model of the fleet solved out of how many."""
    stats = LabelStats()
    for name, (hits, sessions) in solved.items():
        for i in range(sessions):
            stats.add(
                model=f"fake/{name.replace('_', '-')}",
                task="qa",
                family=prompt_family(req),
                label=float(i < hits),
                session=f"{name}-{i}",
            )
    return stats


def test_the_reference_model_is_the_cheapest_likely_hosted_one_unless_the_app_names_one() -> None:
    free = candidate(
        "fake/local-good",
        local=True,
        input_per_mtok=0.0,
        output_per_mtok=0.0,
        tiers=[],
        quality_prior={"default": 0.82},
    )
    cands = [free, *fleet()]

    def asked(snap: Snapshot = SNAP, **kw: Any) -> tuple[str, str]:
        inp = decision_input(request(), cands, policy=ECONOMY, serving=OWN, **kw)
        decision = router(cands).decide(inp, snap)
        return decision.trace["floor"]["reference_model"], decision.model

    # The free one serves first, but the reference is the cheapest one that a role can fall back on.
    assert asked() == ("fake/api-mini", "fake/local-good")
    assert asked(app_reference="fake/api-pro") == ("fake/api-pro", "fake/local-good")
    # One that the request may never go to gives way to the default, and private data stays local.
    barred = Limits(app_models=("fake/local-*", "fake/api-mini"))
    assert asked(app_reference="fake/api-pro", limits=barred)[0] == "fake/api-mini"
    private = Limits(sensitivity="private")
    assert asked(app_reference="fake/api-pro", limits=private) == (free.model, free.model)
    # One that is only out for now stays the reference, so an outage settles nothing.
    down = Snapshot(
        taken_at=SNAP.taken_at,
        backends={Snapshot.backend_key("p1", "fake/api-mini"): BackendState(breaker="open")},
    )
    assert asked(down)[0] == "fake/api-mini"


def test_a_role_that_no_model_does_well_goes_to_the_cheapest_one_beside_the_reference() -> None:
    """Regression test for v1.2.0, which gave such a role to the dearest guess in the end."""
    cands = fleet()
    req = request(user("What is the capital of France?"))
    stats = role_of(req, api_mini=(30, 40), local_small=(28, 40))
    asks: dict[str, Any] = {"policy": ECONOMY, "task_hint": "qa"}

    def decide(rule: ServingConfig = OWN, **kw: Any) -> Any:
        return router(cands, stats).decide(
            decision_input(req, cands, serving=rule, **asks, **kw), SNAP
        )

    assert decide(OWN.model_copy(update={"below_reference": None})).model == "fake/api-pro"
    settled = decide()
    assert (settled.model, settled.degraded) == ("fake/local-small", "floor_unmet")
    assert settled.trace["reasons"] == ["cheapest_meeting_floor", "floor_lowered"]
    floor = settled.trace["floor"]
    assert (floor["value"], floor["reference_model"], floor["ruled_out"]) == (
        0.85,
        "fake/api-mini",
        True,
    )
    mini = next(c for c in settled.trace["candidates"] if c["model"] == "fake/api-mini")
    assert floor["lowered_to"] == pytest.approx(mini["q"] - 0.06)
    shown = render_explain({"id": "r", "app": "a", "requested_model": "m"}, settled.trace, [])
    assert (
        "The app's reference model fake/api-mini misses it by its own labels, and no other model "
        "meets it or is likely to, so the cheapest one with a predicted quality of at least "
        f"{floor['lowered_to']:.3f} serves." in shown
    )
    # An app that names the dearer one as its reference has the router try it, and a strict floor
    # is still a floor.
    named = decide(app_reference="fake/api-pro")
    assert (named.model, named.degraded) == ("fake/api-pro", "floor_unproved")
    assert "ruled_out" not in named.trace["floor"]
    with pytest.raises(QualityFloorUnmet):
        decide(floor_strict=True)
    # A request that names a reference of its own asks for a model as good as that one, whatever
    # its app settles for.
    aliased = decide(reference_model="fake/api-pro")
    assert aliased.model == "fake/api-pro"
    assert aliased.trace["floor"]["source"] == "reference"


def test_the_settings_give_the_rules_of_the_older_releases_back() -> None:
    cands = fleet()
    req = request(user("What is the capital of France?"))
    stats = role_of(req, api_pro=(20, 20))
    asks: dict[str, Any] = {"policy": ECONOMY, "task_hint": "qa"}

    def model(rule: ServingConfig | None, known: LabelStats | None = None) -> str:
        inp = decision_input(req, cands, serving=rule, **asks)
        return router(cands, known).decide(inp, SNAP).model

    # Under the rule of v1.2.0 a model that met the floor went first, whatever it cost.
    assert model(ServingConfig(below_reference=None), stats) == "fake/api-pro"
    assert model(ServingConfig(), stats) == "fake/api-mini"
    # Under that of v1.1.0 the highest guess served every role of an empty ledger.
    assert model(ServingConfig(proof="any", start=None)) == model(None) == "fake/api-pro"
    assert model(ServingConfig()) == "fake/api-mini"


def test_a_dearer_model_that_proved_itself_keeps_a_role_that_the_reference_fails() -> None:
    cands = fleet()
    req = request(user("What is the capital of France?"))
    asks: dict[str, Any] = {"policy": ECONOMY, "task_hint": "qa", "serving": OWN}
    late = role_of(req, api_pro=(20, 20))
    # The cheaper one comes later and is only likely, and it still goes first.
    first = router(cands, late).decide(decision_input(req, cands, **asks), SNAP)
    assert (first.model, first.degraded) == ("fake/api-mini", "floor_unproved")
    failed = role_of(req, api_pro=(20, 20), api_mini=(10, 20))
    then = router(cands, failed).decide(decision_input(req, cands, **asks), SNAP)
    assert (then.model, then.degraded) == ("fake/api-pro", None)
    assert then.trace["floor"]["ruled_out"] is True
    assert "lowered_to" not in then.trace["floor"]
    shown = render_explain({"id": "r", "app": "a", "requested_model": "m"}, then.trace, [])
    assert "so a dearer model needs labels of its own to serve." in shown


def test_a_trained_predictor_s_evidence_counts_as_labels_of_each_model() -> None:
    """A trained predictor knows how each model did on prompts like this one, so where it rules the
    reference model out, a dearer model that it calls likely serves, as it did before."""

    class Trained:
        name, version = "knn", "v1"

        def predict(self, features: Any, models: Any) -> dict[str, QualityEstimate]:
            known = {"fake/api-mini": (0.60, 0.05), "fake/api-pro": (0.90, 0.07)}
            return {
                m: QualityEstimate(*known.get(m, (0.30, 0.05)), support=32.0, own=32.0)
                for m in models
            }

    cands = fleet()
    trained = Router(classifier=TaskClassifier(), predictor=Trained())
    inp = decision_input(request(user("A hard one.")), cands, policy=ECONOMY, serving=OWN)
    decision = trained.decide(inp, SNAP)
    assert (decision.model, decision.degraded) == ("fake/api-pro", "floor_unproved")
    assert decision.trace["floor"]["ruled_out"] is True


def test_nothing_feasible_is_a_422_that_keeps_its_trace() -> None:
    cands = fleet()
    inp = decision_input(request(), cands, limits=Limits(key_models=("fake/none",)))
    with pytest.raises(NoFeasibleModel) as info:
        router(cands).decide(inp, SNAP)
    assert info.value.details["eliminated"] == {c.model: "not_allowed" for c in cands}
    assert {c["eliminated"] for c in info.value.details["trace"]["candidates"]} == {"not_allowed"}


def test_on_no_feasible_can_relax_the_cost_cap() -> None:
    cands = fleet()[1:]
    inp = decision_input(
        request(), cands, limits=Limits(max_cost_usd=0.0), on_no_feasible="relax_cost_cap"
    )
    decision = router(cands).decide(inp, SNAP)
    assert decision.degraded == "relaxed_cost_cap"
    assert decision.trace["reasons"][0] == "relaxed_cost_cap"
    strict = decision_input(request(), cands, limits=Limits(max_cost_usd=0.0))
    with pytest.raises(NoFeasibleModel):
        router(cands).decide(strict, SNAP)


def test_floor_strict_refuses_rather_than_degrading() -> None:
    cands = fleet()
    inp = decision_input(request(), cands, floor=0.99, floor_strict=True)
    with pytest.raises(QualityFloorUnmet):
        router(cands).decide(inp, SNAP)


def test_a_model_without_reasoning_serves_with_reasoning_disabled() -> None:
    plain = [candidate("fake/plain", capabilities={"reasoning": "none"})]
    req = request(params=GenerationParams(reasoning=ReasoningConfig(kind="effort", effort="low")))
    assert router(plain).decide(decision_input(req, plain), SNAP).transforms == (
        "reasoning_disabled",
    )


def test_calibration_ratios_come_from_the_snapshot() -> None:
    cands = fleet()[:1]
    snap = Snapshot(taken_at=SNAP.taken_at, token_ratios={"fake/local-small": 1.5})
    decision = router(cands).decide(decision_input(request(), cands, tokens=1_000), snap)
    assert decision.features.input_tokens == {"fake/local-small": 1_500}
    exact = decision_input(request(), cands, tokens=1_000)
    exact = type(exact)(**{**exact.__dict__, "exact_tokens": frozenset({"fake/local-small"})})
    assert router(cands).decide(exact, snap).features.input_tokens == {"fake/local-small": 1_000}


def test_rules_delegate_to_other_policies_and_models() -> None:
    cands = fleet()
    rules = PolicyConfig(
        type="rules",
        rules=[
            RuleConfig(when={"task": "summarize"}, model="fake/api-mini"),
            RuleConfig(when={"task": "code"}, policy="quality"),
        ],
        default="economy",
    )
    policies = {"quality": PolicyConfig(type="quality"), "economy": PolicyConfig(type="economy")}

    def pick(text: str) -> Any:
        inp = decision_input(
            request(user(text)),
            cands,
            policy=rules,
            policy_name="routed",
            policies=policies,
            floor=0.0,
        )
        return router(cands).decide(inp, SNAP)

    assert pick("Summarize this article").model == "fake/api-mini"
    coded = pick("Write a python function to sort a list")
    assert coded.model == "fake/api-pro"
    assert coded.trace["reasons"][0] == "rule:quality"
    assert pick("hello there").model == "fake/local-small"


def test_a_cascade_policy_plans_its_feasible_steps_in_order() -> None:
    cands = fleet()
    cascade = PolicyConfig.model_validate(
        {
            "type": "cascade",
            "steps": [
                {"model": "fake/api-mini", "verifiers": ["schema", "logprob"], "threshold": 0.7},
                {"model": "fake/gone"},
                {"model": "fake/api-pro"},
            ],
        }
    )
    decision = router(cands).decide(decision_input(request(), cands, policy=cascade), SNAP)
    assert decision.plan_type == "cascade"
    assert [(s.model, s.verifiers, s.threshold) for s in decision.steps] == [
        ("fake/api-mini", ("schema", "logprob"), 0.7),
        ("fake/api-pro", (), 0.8),
    ]
    assert decision.trace["plan"]["type"] == "cascade"
    assert decision.model in {"fake/api-mini", "fake/api-pro"}
    single = PolicyConfig.model_validate({"type": "cascade", "steps": [{"model": "fake/api-pro"}]})
    assert (
        router(cands).decide(decision_input(request(), cands, policy=single), SNAP).plan_type
        == "single"
    )


def test_bandits_rank_like_their_base_policy_until_built() -> None:
    cands = fleet()
    bandit = PolicyConfig(type="bandit", base="economy")
    inp = decision_input(
        request(),
        cands,
        policy=bandit,
        policies={"economy": PolicyConfig(type="economy")},
        floor=0.0,
    )
    assert router(cands).decide(inp, SNAP).model == "fake/local-small"


def test_decision_time_p99_is_under_ten_ms_without_embedding() -> None:
    """The M5 latency target, measured on fourteen candidates like the real catalog."""
    cands = [
        candidate(
            f"fake/m{i:02d}",
            local=i < 2,
            input_per_mtok=0.1 * i,
            output_per_mtok=0.5 * i,
            quality_prior={"default": 0.6 + i / 50},
        )
        for i in range(14)
    ]
    r = router(cands)
    times: list[float] = []
    for i in range(640):
        req = request(user(f"Question number {i}: what is the answer to life?"))
        started = time.perf_counter()
        r.decide(decision_input(req, cands), SNAP)
        times.append((time.perf_counter() - started) * 1000)
    p99 = statistics.quantiles(times, n=100)[98]
    assert p99 <= 10.0, f"p99 decision time {p99:.2f} ms"


def test_explain_output_matches_its_snapshot() -> None:
    cands = fleet()
    req = request(user("What is the capital of France?"))
    req = req.model_copy(
        update={"request_id": "01JDQ8V6X3K9M2T4R7B1C5N0PZ", "requested_model": "switchyard/auto"}
    )
    decision = router(cands).decide(
        decision_input(req, cands, reference_model="fake/api-pro"), SNAP
    )
    row = {
        "id": req.request_id,
        "app": "default",
        "requested_model": "switchyard/auto",
        "status": "ok",
        "total_ms": 812,
        "cost_nusd": 41_000,
    }
    tries = [
        {
            "n": 1,
            "backend_id": "p1",
            "model": decision.model,
            "status": "ok",
            "total_ms": 800,
            "cost_nusd": 41_000,
        }
    ]
    text = render_explain(row, decision.trace, tries)
    golden = GOLDEN / "routed.txt"
    if os.environ.get("UPDATE_GOLDEN") == "1":
        golden.write_text(text)
    assert text == golden.read_text()


def test_expected_cascade_cost_nests_each_escalation() -> None:
    from switchyard.routing.engine import expected_cascade_cost

    # c1 + p1 (c2 + p2 c3) = 1 + 0.5 (10 + 0.2 x 100) = 16.
    assert expected_cascade_cost([1.0, 10.0, 100.0], [0.5, 0.2, 0.9]) == pytest.approx(16.0)
    assert expected_cascade_cost([3.0], [1.0]) == pytest.approx(3.0)
    assert expected_cascade_cost([], []) == 0.0


def test_a_sleeping_backend_counts_its_wake_time_once() -> None:
    """Regression: the estimate already held the wake time and `asleep_too_slow` added it again,
    so a sleeping model that could wake and answer within the target was refused."""
    cands = [
        candidate(
            "fake/local",
            local=True,
            input_per_mtok=0.0,
            output_per_mtok=0.0,
            tiers=[],
            latency_prior={"ttft_ms_p50": 300, "output_tps_p50": 1000},
        )
    ]
    req = request(user("hi"), stream=True)
    limits = Limits(latency_slo_ms=3_000)

    def asleep(wake_s: float) -> Snapshot:
        state = BackendState(asleep=True, wake_s=wake_s)
        return Snapshot(
            taken_at=SNAP.taken_at, backends={Snapshot.backend_key("p1", "fake/local"): state}
        )

    # Awake, the first token takes 300 ms plus 50 ms of prefill, so a 2 s wake fits in 3 s.
    decision = router(cands).decide(decision_input(req, cands, limits=limits), asleep(2.0))
    assert decision.model == "fake/local"
    with pytest.raises(NoFeasibleModel) as info:
        router(cands).decide(decision_input(req, cands, limits=limits), asleep(2.9))
    assert info.value.details["eliminated"] == {"fake/local": "asleep_too_slow"}


def test_a_local_model_costs_its_gpu_time_at_its_backends_price() -> None:
    from switchyard.local.latency_model import LocalLatencyModel

    cands = fleet()
    r = router(cands)
    model = LocalLatencyModel(
        ttft_base_ms=10.0,
        prefill_tps=10_000.0,
        tpot_ms=20.0,
        slowdown_per_seq=0.0,
        queue_step_ms=5.0,
        max_num_seqs=8,
    )
    r.local_latency["fake/local-small"] = model
    priced = BackendState(running=3, gpu_usd_per_s=0.01)
    snap = Snapshot(
        taken_at=SNAP.taken_at, backends={Snapshot.backend_key("p1", "fake/local-small"): priced}
    )
    req = request(user("What is the capital of France?"))
    decision = r.decide(decision_input(req, cands), snap)
    local = next(c for c in decision.trace["candidates"] if c["model"] == "fake/local-small")
    output = r.output_tokens(
        "fake/local-small", cands[0].entry, decision.trace["features"]["task"], None
    )
    # Four requests share the batch, each token takes 20 ms, so decode runs at 200 tokens a second,
    # and 1,000 uncached prompt tokens take 0.1 s at 10,000 a second.
    g = 1_000 / 10_000 + output / (4 * 1000.0 / 20.0)
    assert local["cost_usd"] == pytest.approx(g * 0.01, rel=1e-6)


def test_a_congestion_price_sends_traffic_to_an_api_model() -> None:
    # Equal quality, so only cost decides, and the local model is free while its GPU is calm.
    cands = [
        candidate(
            "fake/local-small",
            local=True,
            input_per_mtok=0.0,
            output_per_mtok=0.0,
            tiers=[],
            quality_prior={"default": 0.80},
        ),
        candidate(
            "fake/api-mini",
            input_per_mtok=0.1,
            output_per_mtok=0.5,
            tiers=[],
            quality_prior={"default": 0.80},
        ),
    ]
    req = request(user("What is the capital of France?"))
    calm = router(cands).decide(decision_input(req, cands), SNAP)
    assert calm.model == "fake/local-small"
    crowded = BackendState(running=30, gpu_usd_per_s=5.0)
    snap = Snapshot(
        taken_at=SNAP.taken_at, backends={Snapshot.backend_key("p1", "fake/local-small"): crowded}
    )
    assert router(cands).decide(decision_input(req, cands), snap).model == "fake/api-mini"
