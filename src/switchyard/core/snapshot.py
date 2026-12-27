"""The frozen view of live state that a routing decision reads (design section 7.1).

The router is a pure function of the request, this snapshot, the config,
the router artifacts and a seeded random generator, so anything that
changes while the gateway runs, such as a breaker's state or a calibration
ratio, is copied in here first. Replaying a request with the same snapshot
therefore gives the same decision, which is what makes traces explainable.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class BackendState:
    """One (backend, model) pair as the router sees it."""

    breaker: str = "closed"
    healthy: bool = True
    queue_full: bool = False
    rate_wait_s: float = 0.0
    asleep: bool = False
    wake_s: float = 0.0
    waiting: int = 0
    running: int = 0
    kv_cache_usage: float = 0.0
    # A local backend's marginal price per GPU-second, its extra energy plus the
    # congestion price, and a serverless one's price per wall-clock second (design section 8.4).
    gpu_usd_per_s: float = 0.0
    wall_usd_per_s: float = 0.0
    # How fast a hosted model has been lately, from its last answers in the ledger, or None while
    # it has too few of them and its catalog prior stands (design section 10.5).
    ttft_ms: float | None = None
    output_tps: float | None = None

    def as_dict(self) -> dict[str, Any]:
        """What `asdict` gives, without its walk through every value, because each one here is a
        plain number, text or flag. A decision needs it twice for every candidate."""
        return dict(vars(self))


@dataclass(frozen=True)
class Snapshot:
    taken_at: str
    lambda_: float = 40.0
    mu: float = 0.5
    backends: dict[str, BackendState] = field(default_factory=lambda: dict[str, BackendState]())
    token_ratios: dict[str, float] = field(default_factory=lambda: dict[str, float]())
    budgets_exhausted: tuple[str, ...] = ()
    budget_remaining_usd: dict[str, float] = field(default_factory=lambda: dict[str, float]())
    session_model: str | None = None

    @staticmethod
    def backend_key(provider_id: str, model: str) -> str:
        return f"{provider_id}|{model}"

    def backend(self, provider_id: str, model: str) -> BackendState:
        return self.backends.get(self.backend_key(provider_id, model), BackendState())

    def as_dict(self) -> dict[str, Any]:
        data = dict(vars(self))
        data["lambda"] = data.pop("lambda_")
        data["backends"] = {key: state.as_dict() for key, state in self.backends.items()}
        data["token_ratios"] = dict(self.token_ratios)
        data["budget_remaining_usd"] = dict(self.budget_remaining_usd)
        return data

    def digest(self) -> str:
        """A hash of everything the snapshot holds, which a decision row keeps to tie a trace to its inputs."""
        payload = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Snapshot:
        raw = dict(data)
        raw["lambda_"] = raw.pop("lambda", 40.0)
        raw["backends"] = {k: BackendState(**v) for k, v in raw.get("backends", {}).items()}
        raw["budgets_exhausted"] = tuple(raw.get("budgets_exhausted", ()))
        return cls(**raw)
