"""Budget pacing, which tunes each app's price of a dollar so spend tracks its budget (design section 8.6).

Spending a budget well over a period means picking the most quality whose
total cost stays within it, and the Lagrangian relaxation of that problem
routes each request by the largest q - lambda c, which is the utility
policy itself, so pacing comes down to choosing lambda. Every minute the
error e = (S - B F(t)) / B compares spend so far, S, with the budget B times
F(t), the share of the period's traffic expected by now, and lambda becomes
lambda exp(eta e), clipped to its range. Spending ahead of plan raises
lambda and sends traffic to cheaper models, and spending behind lowers it.
F(t) is linear in the period's elapsed time until the ledger has a traffic
curve, and at the soft limit lambda gets an extra multiplier.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime

ETA = 2.0
LAMBDA_MIN = 1.0
LAMBDA_MAX = 100_000.0
SOFT_MULTIPLIER = 2.0


def linear_share(now: datetime, start: datetime, end: datetime) -> float:
    span = (end - start).total_seconds()
    return min(1.0, max(0.0, (now - start).total_seconds() / span)) if span > 0 else 1.0


def pace(
    lam: float,
    spent: float,
    budget: float,
    share: float,
    *,
    eta: float = ETA,
    lam_min: float = LAMBDA_MIN,
    lam_max: float = LAMBDA_MAX,
) -> float:
    """One step of the controller, which leaves lambda alone for an empty budget."""
    if budget <= 0:
        return lam
    error = (spent - budget * share) / budget
    # The step is taken on log(lambda) and compared there, so a huge error cannot overflow.
    target = math.log(lam) + eta * error
    if target >= math.log(lam_max):
        return lam_max
    if target <= math.log(lam_min):
        return lam_min
    return math.exp(target)


@dataclass
class Pacer:
    """Each app's current lambda, which starts at its configured value and moves every minute."""

    lambdas: dict[str, float] = field(default_factory=lambda: dict[str, float]())
    soft: set[str] = field(default_factory=lambda: set[str]())

    def lambda_for(self, app: str, default: float) -> float:
        lam = self.lambdas.get(app, default)
        return lam * SOFT_MULTIPLIER if app in self.soft else lam

    def update(
        self, app: str, base: float, spent: float, budget: float, share: float, *, soft: bool
    ) -> float:
        self.lambdas[app] = pace(self.lambdas.get(app, base), spent, budget, share)
        if soft:
            self.soft.add(app)
        else:
            self.soft.discard(app)
        return self.lambda_for(app, base)
