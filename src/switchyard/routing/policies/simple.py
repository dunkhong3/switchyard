"""The fixed, rules, utility, economy and quality policies (design section 7.6).

A policy ranks the feasible candidates, and the first in the ranking serves
while the next ones are the fallbacks. Ties always break by lower cost and
then by model ID, so the same inputs give the same ranking on every run.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, cast

from switchyard.core.config import PolicyConfig, RuleConfig
from switchyard.routing.features import Features

RULE_KEYS = frozenset(
    {
        "task",
        "app",
        "tags",
        "family",
        "tools",
        "turn_kind",
        "has_schema",
        "sensitivity",
        "min_input_tokens",
        "max_input_tokens",
    }
)
# How many labels of its own on a role it takes to rule the app's reference model out of it. After
# fewer, a single failure could, and even a model that is right 99 times in 100 has one early on.
RULED_OUT_FROM = 3


@dataclass(frozen=True)
class Scored:
    """One feasible candidate with the predictions a policy compares."""

    model: str
    q: float
    q_std: float
    q_lcb: float
    support: float
    cost_usd: float
    latency_p90_ms: float
    overshoot: float
    utility: float
    # The role's own evidence for the model and how many of the role's labels were failures.
    own: float = 0.0
    failures: float = 0.0
    # What the time past the latency target is worth in dollars, by the policy's own weights.
    late_usd: float = 0.0

    @property
    def price_usd(self) -> float:
        """What the model costs once its lateness counts, which is how 'economy' compares."""
        return self.cost_usd + self.late_usd

    @property
    def q_ucb(self) -> float:
        """The upper bound, which is as far above the predicted quality as the lower is under it."""
        return 2 * self.q - self.q_lcb


@dataclass(frozen=True)
class Serving:
    """What a model must show before a policy with a floor serves a role with it (section 7.6).

    A model meets the floor when the lower bound of its predicted quality
    reaches it and, with `own`, when labels of its own on the role are behind
    that bound, so the catalog's guess proves nothing by itself. One whose
    predicted quality reaches `start` is likely to meet it, and the first of
    all these in the policy's order serves. With a `start` of None no model is
    likely, and until one meets the floor the one with the highest predicted
    quality serves. With a `below` of None those that meet the floor go ahead
    of the likely ones, and the app's reference model counts for nothing.
    """

    floor: float
    strict: bool = False
    own: bool = False
    start: float | None = None
    # How far under the reference model's predicted quality the floor drops when no model is left.
    below: float | None = None
    # What `beside` sets, which is the reference model while the floor is still in its reach, and
    # once it is not, the price above which a guess counts for nothing and whether the floor dropped.
    reference: str | None = None
    guess_usd: float = math.inf
    lowered: bool = False

    def met_by(self, s: Scored) -> bool:
        return s.q_lcb >= self.floor and (s.own > 0 or not self.own)

    def likely(self, s: Scored) -> bool:
        if self.start is None:
            return False
        counts = s.own > 0 or s.cost_usd <= self.guess_usd
        return s.model == self.reference or (counts and s.q >= self.start)

    def beside(self, reference: Scored, scored: Sequence[Scored]) -> Serving:
        """The same rule beside the app's reference model, past whose price no guess leads.

        The reference model may serve until a few labels of its own on the role
        put even its upper bound under the floor. From then on a model that
        costs more is likely only with labels of its own, and when no model is
        left that meets the floor or is likely to, `start` drops to `below`
        under the reference model's predicted quality.
        """
        if reference.own < RULED_OUT_FROM or reference.q_ucb >= self.floor:
            return replace(self, reference=reference.model)
        ruled_out = replace(self, guess_usd=reference.cost_usd)
        if any(ruled_out.met_by(s) or ruled_out.likely(s) for s in scored):
            return ruled_out
        return replace(ruled_out, start=reference.q - (self.below or 0.0), lowered=True)


@dataclass
class Choice:
    ranking: list[str]
    reasons: list[str] = field(default_factory=lambda: list[str]())
    degraded: str | None = None


class FloorUnmet(Exception):
    """No candidate meets the quality floor and the app asked for `floor_strict`."""


def by_quality(s: Scored) -> tuple[float, float, str]:
    return (-s.q, s.cost_usd, s.model)


def by_utility(s: Scored) -> tuple[float, float, str]:
    return (-s.utility, s.cost_usd, s.model)


def by_price(s: Scored) -> tuple[float, float, str]:
    return (s.price_usd, -s.q, s.model)


def _floored(
    scored: Sequence[Scored],
    rule: Serving,
    key: Callable[[Scored], tuple[float, float, str]],
    reason: str,
) -> Choice:
    """The models that meet the floor or are likely to, in the policy's own order, then those that
    only a guess past the reference model's price says are, and then the rest by quality."""
    meets = [s for s in scored if rule.met_by(s)]
    proved = {s.model for s in meets}
    likely = [s for s in scored if s.model not in proved and rule.likely(s)]
    known = proved | {s.model for s in likely}
    guessed = [
        s for s in scored if s.model not in known and rule.start is not None and s.q >= rule.start
    ]
    # Without a reference model no guess is too dear to count, so nothing is left to come third.
    groups = (meets, likely) if rule.below is None else ([*meets, *likely], guessed)
    able = [s for group in groups for s in sorted(group, key=key)]
    named = {s.model for s in able}
    rest = sorted((s for s in scored if s.model not in named), key=by_quality)
    ranking = [s.model for s in (*able, *rest)]
    if rule.strict and not meets:
        raise FloorUnmet(f"no candidate meets the quality floor {rule.floor:.3f}")
    if not able:
        return Choice(ranking, ["highest_quality", "floor_unmet"], "floor_unmet")
    if able[0].model in proved:
        return Choice(ranking, [reason, "floor_met"])
    if rule.lowered:
        return Choice(ranking, [reason, "floor_lowered"], "floor_unmet")
    if able[0].q < (rule.start or 0.0):
        return Choice(ranking, [reason, "reference_model"], "floor_unproved")
    return Choice(ranking, [reason, "floor_likely"], "floor_unproved")


def utility(scored: Sequence[Scored], rule: Serving) -> Choice:
    return _floored(scored, rule, by_utility, "highest_utility")


def economy(scored: Sequence[Scored], rule: Serving) -> Choice:
    return _floored(scored, rule, by_price, "cheapest_meeting_floor")


def quality(scored: Sequence[Scored]) -> Choice:
    return Choice([s.model for s in sorted(scored, key=by_quality)], ["highest_quality"])


def ladder(scored: Sequence[Scored], thresholds: Mapping[str, float], floor: float) -> Choice:
    """The cheapest model whose predicted quality reaches its own threshold, which is RouteLLM's
    threshold router for many models, with the floor standing in for a model without one."""
    rest = sorted(scored, key=by_quality)
    for s in sorted(scored, key=lambda s: (s.cost_usd, s.model)):
        if s.q >= thresholds.get(s.model, floor):
            return Choice(
                [s.model, *(r.model for r in rest if r.model != s.model)], ["ladder_threshold_met"]
            )
    return Choice([r.model for r in rest], ["ladder_top"])


def fixed(policy: PolicyConfig, scored: Sequence[Scored]) -> Choice:
    """The configured model, then its fallbacks in order, skipping any the constraints removed."""
    feasible = {s.model for s in scored}
    order = [m for m in [policy.model, *policy.fallbacks] if m is not None and m in feasible]
    return Choice(order, ["fixed"] if order and order[0] == policy.model else ["fixed_fallback"])


def _as_list(value: Any) -> list[Any]:
    return list(cast(Sequence[Any], value)) if isinstance(value, list | tuple) else [value]


def rule_matches(when: Mapping[str, Any], features: Features) -> bool:
    unknown = set(when) - RULE_KEYS
    if unknown:
        raise ValueError(f"unknown rule keys {sorted(unknown)}")
    tokens = max(features.input_tokens.values(), default=0)
    checks: dict[str, Callable[[Any], bool]] = {
        "task": lambda v: features.task in _as_list(v),
        "app": lambda v: features.app in _as_list(v),
        "family": lambda v: features.prompt_family in _as_list(v),
        "turn_kind": lambda v: features.turn_kind in _as_list(v),
        "sensitivity": lambda v: features.sensitivity in _as_list(v),
        "tools": lambda v: features.has_tools == bool(v),
        "has_schema": lambda v: features.has_schema == bool(v),
        "tags": lambda v: all(features.tags.get(k) == str(x) for k, x in dict(v).items()),
        "min_input_tokens": lambda v: tokens >= int(v),
        "max_input_tokens": lambda v: tokens <= int(v),
    }
    return all(checks[k](v) for k, v in when.items())


def first_rule(rules: Sequence[RuleConfig], features: Features) -> RuleConfig | None:
    return next((r for r in rules if rule_matches(r.when, features)), None)
