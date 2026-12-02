"""The `lin_ts` bandit against epsilon-greedy in simulation (acceptance check of M15).

A synthetic world has a few models and a stream of requests, each with a
task, token counts and an embedding-like vector. Each model's true reward,
which is its chance of an acceptable answer minus lambda times its cost,
depends on all of them, and the offline predictor that both policies start
from knows only each model's average quality for each task, so part of what
decides the best model is left for learning. Both policies see the same
requests, start from the same offset and update their posteriors in the
same nightly batches, every `batch` requests, so they differ only in how
they explore. Epsilon-greedy picks the best posterior mean and, with chance
epsilon, a model at random, while Thompson sampling draws from the
posterior. Regret is the expected reward the best model would have earned
minus the expected reward of the model chosen, summed over the requests.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from switchyard.routing.bandit import LinTS

Vector = npt.NDArray[np.float64]
TASKS = ("extract", "classify", "summarize", "reason", "code", "chat")


@dataclass(frozen=True)
class World:
    models: tuple[str, ...]
    task_p: Vector
    task_quality: Vector  # models by tasks, the offline predictor's view
    weights: Vector  # models by embedding dimensions, what the offline view misses
    cost_per_ktok: Vector
    lam: float
    dims: int


def world(seed: int, models: int = 4, dims: int = 8, lam: float = 0.02) -> World:
    rng = np.random.default_rng(seed)
    return World(
        models=tuple(f"fake/m{i}" for i in range(models)),
        task_p=rng.dirichlet(np.ones(len(TASKS))),
        task_quality=rng.uniform(0.45, 0.9, size=(models, len(TASKS))),
        weights=rng.normal(0.0, 0.35, size=(models, dims)),
        cost_per_ktok=np.sort(rng.uniform(0.0, 1.0, size=models)),
        lam=lam,
        dims=dims,
    )


def _sigmoid(z: Vector) -> Vector:
    return 1.0 / (1.0 + np.exp(-z))


def requests(w: World, n: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    task = rng.choice(len(TASKS), size=n, p=w.task_p)
    tokens = np.exp(rng.uniform(math.log(200), math.log(8_000), size=n)).astype(int)
    emb = rng.normal(0.0, 1.0, size=(n, w.dims))
    logit = np.log(w.task_quality / (1 - w.task_quality))  # models by tasks
    quality = _sigmoid(logit[:, task].T + emb @ w.weights.T)  # requests by models
    cost = (tokens[:, None] / 1000.0) * w.cost_per_ktok[None, :]
    expected = quality - w.lam * cost
    offset = w.task_quality[:, task].T - w.lam * cost
    return {
        "task": task,
        "tokens": tokens,
        "emb": emb,
        "quality": quality,
        "cost": cost,
        "expected": expected,
        "offset": offset,
    }


def run(
    w: World,
    n: int = 50_000,
    seed: int = 0,
    *,
    policy: str = "lin_ts",
    epsilon: float = 0.05,
    batch: int = 1_000,
) -> dict[str, float]:
    """Cumulative regret of one policy over `n` requests, with nightly updates every `batch`."""
    data = requests(w, n, seed)
    rng = random.Random(seed * 7_919 + 1)
    outcomes = np.random.default_rng(seed * 104_729 + 3)
    bandit = LinTS(version="sim", dim=3 + len(TASKS) + w.dims, tasks=TASKS)
    pending: list[tuple[str, Vector, float]] = []
    regret = 0.0
    picks_best = 0
    for i in range(n):
        x = np.concatenate(
            [
                [1.0],
                [1.0 if data["task"][i] == t else 0.0 for t in range(len(TASKS))],
                [math.log1p(int(data["tokens"][i])) / 10.0, 0.0],
                data["emb"][i],
            ]
        )
        offsets = {m: float(data["offset"][i, k]) for k, m in enumerate(w.models)}
        if policy == "lin_ts":
            chosen = str(bandit.choose(w.models, offsets, x, rng, draws=1)["chosen"])
        else:
            means, _ = bandit.residuals(w.models, x)
            if rng.random() < epsilon:
                chosen = w.models[rng.randrange(len(w.models))]
            else:
                scores = [offsets[m] + float(means[k]) for k, m in enumerate(w.models)]
                chosen = w.models[int(np.argmax(scores))]
        k = w.models.index(chosen)
        best = float(np.max(data["expected"][i]))
        regret += best - float(data["expected"][i, k])
        picks_best += int(math.isclose(best, float(data["expected"][i, k])))
        y = float(outcomes.random() < data["quality"][i, k])
        reward = y - w.lam * float(data["cost"][i, k])
        pending.append((chosen, x, reward - offsets[chosen]))
        if len(pending) >= batch:
            bandit.update(pending)
            pending = []
    return {"regret": regret, "best_share": picks_best / n, "requests": n}


def compare(seeds: int = 3, n: int = 50_000, epsilon: float = 0.05) -> dict[str, Any]:
    """Each policy's regret on the same worlds and requests, seed by seed."""
    rows: list[dict[str, Any]] = []
    for seed in range(seeds):
        w = world(seed)
        ts = run(w, n, seed, policy="lin_ts")
        eg = run(w, n, seed, policy="epsilon_greedy", epsilon=epsilon)
        rows.append(
            {
                "seed": seed,
                "lin_ts": ts["regret"],
                "epsilon_greedy": eg["regret"],
                "lin_ts_best_share": ts["best_share"],
                "epsilon_greedy_best_share": eg["best_share"],
            }
        )
    return {
        "requests": n,
        "epsilon": epsilon,
        "rows": rows,
        "lin_ts_mean_regret": float(np.mean([r["lin_ts"] for r in rows])),
        "epsilon_greedy_mean_regret": float(np.mean([r["epsilon_greedy"] for r in rows])),
    }
