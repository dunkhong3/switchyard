"""Mapping between the two ways clients ask for thinking, a token budget or an effort level.

Anthropic's older models take a budget of thinking tokens, while its current
models and the OpenAI format take an effort level, so a request in one style
is translated into the other by these two tables.
"""

from __future__ import annotations

from switchyard.core.types import ReasoningConfig

EFFORT_FOR_BUDGET = ((2048, "low"), (8192, "medium"), (24_576, "high"))
BUDGET_FOR_EFFORT = {
    "minimal": 1024,
    "low": 2048,
    "medium": 8192,
    "high": 16_384,
    "xhigh": 24_576,
    "max": 32_768,
}


def effort_for_budget(budget: int) -> str:
    for limit, effort in EFFORT_FOR_BUDGET:
        if budget <= limit:
            return effort
    return "xhigh"


def effort_for(reasoning: ReasoningConfig) -> str | None:
    """The effort level a request implies, or None when it switches thinking off."""
    if not reasoning.wants_reasoning:
        return None
    if reasoning.effort is not None:
        return reasoning.effort
    if reasoning.budget_tokens is not None:
        return effort_for_budget(reasoning.budget_tokens)
    return "medium"
