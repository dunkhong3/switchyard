"""Candidates, inputs and routers built in code for routing tests."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from support.catalog import entry
from switchyard.core.config import PolicyConfig
from switchyard.core.types import CanonicalRequest
from switchyard.routing.constraints import Backend, Candidate, Limits
from switchyard.routing.engine import DecisionInput, Router
from switchyard.routing.predictors.base import LabelStats
from switchyard.routing.predictors.prior import PriorPredictor
from switchyard.routing.tasks import TaskClassifier


def candidate(
    model: str,
    *,
    local: bool = False,
    providers: Sequence[str] = ("p1",),
    **entry_kw: Any,
) -> Candidate:
    return Candidate(
        model=model,
        entry=entry(model=model, **entry_kw),
        backends=tuple(Backend(p, local) for p in providers),
    )


def router(cands: Sequence[Candidate], stats: LabelStats | None = None) -> Router:
    return Router(
        classifier=TaskClassifier(),
        predictor=PriorPredictor({c.model: c.entry for c in cands}, stats or LabelStats()),
    )


def decision_input(
    req: CanonicalRequest,
    cands: Sequence[Candidate],
    *,
    policy: PolicyConfig | None = None,
    policy_name: str = "balanced",
    policies: dict[str, PolicyConfig] | None = None,
    limits: Limits | None = None,
    tokens: int = 1_000,
    **kw: Any,
) -> DecisionInput:
    chosen = policy or PolicyConfig(type="utility")
    return DecisionInput(
        req=req,
        candidates=tuple(cands),
        raw_tokens={c.model: tokens for c in cands},
        exact_tokens=frozenset(),
        limits=limits or Limits(),
        policy_name=policy_name,
        policy=chosen,
        policies={policy_name: chosen, **(policies or {})},
        output_reserve={c.model: 1_000 for c in cands},
        **kw,
    )
