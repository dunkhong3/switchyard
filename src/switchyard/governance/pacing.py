"""Budget pacing, which tunes each app's price of a dollar so spend tracks its budget (design section 8.6).

Spending a budget well over a period means picking the most quality whose
total cost stays within it, and the Lagrangian relaxation of that problem
routes each request by the largest q - lambda c, which is the utility
policy itself, so pacing comes down to choosing lambda. Every minute the
error e = (S - B F(t)) / B compares spend so far, S, with the budget B times
F(t), the share of the period's traffic expected by now, and lambda becomes
lambda exp(eta e), clipped to its range. Spending ahead of plan raises
lambda and sends traffic to cheaper models, and spending behind lowers it.
F(t) is linear in the period's elapsed time until there is a traffic curve
of past arrivals by hour, and at the soft limit lambda gets an extra
multiplier, 1.5 by default. The gain eta is 0.5 rather than the design's 2, because over a
simulated day the update, which acts on spend that is already a running
total, drove lambda round a cycle between 11 and 182 at a gain of 2, while
0.5 kept it between 37 and 74 and tracked the budget more closely (ADR 0023).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

ETA = 0.5
LAMBDA_MIN = 1.0
LAMBDA_MAX = 100_000.0
SOFT_MULTIPLIER = 1.5


def linear_share(now: datetime, start: datetime, end: datetime) -> float:
    span = (end - start).total_seconds()
    return min(1.0, max(0.0, (now - start).total_seconds() / span)) if span > 0 else 1.0


def curve_share(now: datetime, start: datetime, end: datetime, hourly: Sequence[float]) -> float:
    """The share of a period's traffic expected by now, from relative traffic weights for each hour
    of the day (24 of them) or of the week (168, starting on Monday), in UTC."""
    if not hourly or sum(hourly) <= 0:
        return linear_share(now, start, end)

    def weight_until(moment: datetime) -> float:
        total = 0.0
        cursor = start
        while cursor < moment:
            hour = cursor.replace(minute=0, second=0, microsecond=0)
            nxt = min(hour + timedelta(hours=1), moment)
            index = hour.weekday() * 24 + hour.hour if len(hourly) == 168 else hour.hour
            total += hourly[index % len(hourly)] * (nxt - cursor).total_seconds() / 3600.0
            cursor = nxt
        return total

    whole = weight_until(end)
    return min(1.0, max(0.0, weight_until(min(now, end)) / whole)) if whole > 0 else 1.0


def hourly_curve(arrivals: Sequence[datetime], hours: int = 24) -> list[float]:
    """Relative traffic per hour of the day or week, from past arrival times, such as a ledger's."""
    counts = [0.0] * hours
    for moment in arrivals:
        index = moment.weekday() * 24 + moment.hour if hours == 168 else moment.hour
        counts[index % hours] += 1.0
    return counts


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
    """Each app's current lambda, which starts at its configured value and moves every minute,
    with the gain and the soft-limit multiplier that the config's `pacing` section sets."""

    eta: float = ETA
    soft_multiplier: float = SOFT_MULTIPLIER
    lambdas: dict[str, float] = field(default_factory=lambda: dict[str, float]())
    soft: set[str] = field(default_factory=lambda: set[str]())

    def lambda_for(self, app: str, default: float) -> float:
        lam = self.lambdas.get(app, default)
        return lam * self.soft_multiplier if app in self.soft else lam

    def update(
        self, app: str, base: float, spent: float, budget: float, share: float, *, soft: bool
    ) -> float:
        self.lambdas[app] = pace(self.lambdas.get(app, base), spent, budget, share, eta=self.eta)
        if soft:
            self.soft.add(app)
        else:
            self.soft.discard(app)
        return self.lambda_for(app, base)
