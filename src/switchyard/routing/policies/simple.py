"""The fixed, rules, utility, economy and quality policies (design section 7.6).

A policy ranks the feasible candidates, and the first in the ranking serves
while the next ones are the fallbacks. Ties always break by lower cost and
then by model ID, so the same inputs give the same ranking on every run.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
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


@dataclass(frozen=True)
class Serving:
    """What a model must show before a policy with a floor serves a role with it (section 7.6).

    A model meets the floor when the lower bound of its predicted quality
    reaches it and, with `own`, when labels of its own on the role are behind
    that bound, so the catalog's guess proves nothing by itself. While no model
    meets it, those whose predicted quality reaches `start` may serve, and with
    a `start` of None only the one with the highest may.
    """

    floor: float
    strict: bool = False
    own: bool = False
    start: float | None = None

    def met_by(self, s: Scored) -> bool:
        return s.q_lcb >= self.floor and (s.own > 0 or not self.own)

    def likely(self, s: Scored) -> bool:
        return self.start is not None and s.q >= self.start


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
    """The models that meet the floor in the policy's own order, then those likely to in the same
    order, and then the rest by predicted quality."""
    meets = sorted((s for s in scored if rule.met_by(s)), key=key)
    others = [s for s in scored if not rule.met_by(s)]
    likely = sorted((s for s in others if rule.likely(s)), key=key)
    rest = sorted((s for s in others if not rule.likely(s)), key=by_quality)
    ranking = [s.model for s in (*meets, *likely, *rest)]
    if meets:
        return Choice(ranking, [reason, "floor_met"])
    if rule.strict:
        raise FloorUnmet(f"no candidate meets the quality floor {rule.floor:.3f}")
    if likely:
        return Choice(ranking, [reason, "floor_likely"], "floor_unproved")
    return Choice(ranking, ["highest_quality", "floor_unmet"], "floor_unmet")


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
