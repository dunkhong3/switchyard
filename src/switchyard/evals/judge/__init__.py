"""The LLM judge, which compares or grades answers that no program can check (design section 14.5).

A pairwise judgement asks twice with the two answers in swapped places, so a
judge that prefers whichever answer comes first cannot decide the outcome.
The candidate wins only if it wins in both orders, loses only if it loses
in both, and otherwise ties, and whether the two orders agreed is kept so
reports can give the judge's position consistency. Rubrics are versioned
files, and the rubric's name is part of every judgement's record.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from switchyard.core.judging import RUBRICS, grade, rubric, verdict

Ask = Callable[[str], Awaitable[str]]


@dataclass(frozen=True)
class Pairwise:
    outcome: str  # 'win', 'tie' or 'loss' for the candidate
    first: str | None
    second: str | None
    consistent: bool


async def pairwise(
    ask_first: Ask,
    ask_second: Ask,
    *,
    question: str,
    candidate: str,
    reference: str,
    name: str = "pairwise_v1",
) -> Pairwise:
    """Judge the candidate against the reference in both orders."""
    text = rubric(name)
    one = verdict(
        await ask_first(text.format(question=question, first=candidate, second=reference))
    )
    two = verdict(
        await ask_second(text.format(question=question, first=reference, second=candidate))
    )
    wins = one == "A" and two == "B"
    loses = one == "B" and two == "A"
    consistent = (one, two) in (("A", "B"), ("B", "A"), ("TIE", "TIE"))
    return Pairwise("win" if wins else "loss" if loses else "tie", one, two, consistent)


__all__ = ["RUBRICS", "Ask", "Pairwise", "grade", "pairwise", "rubric", "verdict"]
