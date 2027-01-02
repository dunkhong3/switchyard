"""Prometheus metrics, all prefixed `switchyard_` (design section 13.2).

Each gateway owns its own registry, so tests can build many gateways in one
process without metrics leaking between them. Labels never include request,
session or key IDs, and model labels are only ever catalog IDs, which keeps
the number of time series bounded.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

_LATENCY = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0)
_OVERHEAD = (0.0001, 0.00025, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.01, 0.015, 0.025, 0.05, 0.1)


class Metrics:
    def __init__(self) -> None:
        r = self.registry = CollectorRegistry()
        self.requests_total = Counter(
            "switchyard_requests_total",
            "Requests by outcome",
            ["app", "inbound", "model", "location", "status"],
            registry=r,
        )
        self.request_duration = Histogram(
            "switchyard_request_duration_seconds",
            "End-to-end request time",
            ["app", "model", "stream"],
            buckets=_LATENCY,
            registry=r,
        )
        self.ttft = Histogram(
            "switchyard_ttft_seconds",
            "Time to first token",
            ["app", "model"],
            buckets=_LATENCY,
            registry=r,
        )
        self.overhead = Histogram(
            "switchyard_overhead_seconds",
            "Gateway overhead by stage",
            ["stage"],
            buckets=_OVERHEAD,
            registry=r,
        )
        self.decision_seconds = Histogram(
            "switchyard_decision_seconds",
            "Routing decision time",
            ["policy"],
            buckets=_OVERHEAD,
            registry=r,
        )
        self.tokens_total = Counter(
            "switchyard_tokens_total", "Tokens by kind", ["model", "kind"], registry=r
        )
        self.cost_usd_total = Counter(
            "switchyard_cost_usd_total", "Spend in dollars", ["app", "model", "kind"], registry=r
        )
        self.cache_savings_usd_total = Counter(
            "switchyard_cache_savings_usd_total",
            "Prompt-cache savings",
            ["app", "model"],
            registry=r,
        )
        self.budget_spend_ratio = Gauge(
            "switchyard_budget_spend_ratio", "Spend over limit per budget", ["budget"], registry=r
        )
        # The share of the period's limit the pacing curve allows by now, which the
        # Budgets dashboard draws next to the spend ratio.
        self.budget_pace_ratio = Gauge(
            "switchyard_budget_pace_ratio", "Pacing target per budget", ["budget"], registry=r
        )
        # Three counters beyond design section 13.2, which the Routing dashboard's
        # panels for decisions by task, unmet floors and exploration need.
        self.decisions_total = Counter(
            "switchyard_decisions_total",
            "Routing decisions",
            ["policy", "model", "task"],
            registry=r,
        )
        self.degraded_total = Counter(
            "switchyard_degraded_total", "Degraded decisions", ["reason"], registry=r
        )
        self.explorations_total = Counter(
            "switchyard_explorations_total", "Exploratory decisions", ["policy"], registry=r
        )
        role = ["app", "task", "prompt_family", "model"]
        self.roles_left_total = Counter(
            "switchyard_roles_left_total",
            "Roles that left a model that got worse",
            role,
            registry=r,
        )
        self.role_left_solved_ratio = Gauge(
            "switchyard_role_left_solved_ratio",
            "Share of a role's recent sessions that a worse model had solved when the role left it",
            role,
            registry=r,
        )
        self.new_roles_ratio = Gauge(
            "switchyard_new_roles_ratio",
            "Share of an app's last 50 sessions that had a role never seen before",
            ["app"],
            registry=r,
        )
        self.lambda_gauge = Gauge("switchyard_lambda", "Cost weight per app", ["app"], registry=r)
        self.approvals_pending = Gauge(
            "switchyard_approvals_pending", "Pending approvals", registry=r
        )
        self.breaker_state = Gauge(
            "switchyard_breaker_state",
            "0 closed, 1 half-open, 2 open",
            ["backend", "model"],
            registry=r,
        )
        self.backend_queue_depth = Gauge(
            "switchyard_backend_queue_depth",
            "Waiting requests per backend",
            ["backend"],
            registry=r,
        )
        self.backend_kv_cache_usage = Gauge(
            "switchyard_backend_kv_cache_usage", "KV-cache use per backend", ["backend"], registry=r
        )
        self.cascade_escalations_total = Counter(
            "switchyard_cascade_escalations_total",
            "Cascade escalations",
            ["task", "from_model"],
            registry=r,
        )
        self.response_cache_total = Counter(
            "switchyard_response_cache_total",
            "Response cache lookups",
            ["type", "result"],
            registry=r,
        )
        self.context_transforms_total = Counter(
            "switchyard_context_transforms_total", "Context transforms", ["kind"], registry=r
        )
        self.token_estimate_error_ratio = Histogram(
            "switchyard_token_estimate_error_ratio",
            "Observed over estimated input tokens",
            ["model"],
            buckets=(0.5, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.5, 2.0),
            registry=r,
        )
        self.retries_total = Counter(
            "switchyard_retries_total", "Retries", ["backend", "reason"], registry=r
        )
        self.fallbacks_total = Counter(
            "switchyard_fallbacks_total", "Fallbacks", ["backend", "reason"], registry=r
        )
        self.loop_detected_total = Counter(
            "switchyard_loop_detected_total", "Loop guard trips", ["app"], registry=r
        )
        self.pii_upgrades_total = Counter(
            "switchyard_pii_upgrades_total",
            "Requests raised to private because they carried personal data",
            ["app"],
            registry=r,
        )
        self.ledger_dropped_rows_total = Counter(
            "switchyard_ledger_dropped_rows_total",
            "Ledger rows dropped under pressure",
            ["table"],
            registry=r,
        )
        self.config_reload_failures_total = Counter(
            "switchyard_config_reload_failures_total", "Rejected config reloads", registry=r
        )
        self.event_loop_lag = Gauge(
            "switchyard_event_loop_lag_seconds", "Event-loop lag", registry=r
        )
        self.gpu_power_watts = Gauge(
            "switchyard_gpu_power_watts", "GPU power from NVML", ["gpu"], registry=r
        )
        self.ratelimit_remaining = Gauge(
            "switchyard_ratelimit_remaining",
            "Upstream rate-limit headroom",
            ["provider", "model", "kind"],
            registry=r,
        )
        self.backend_residency = Gauge(
            "switchyard_backend_residency",
            "0 not loaded, 1 asleep, 2 awake",
            ["backend", "model"],
            registry=r,
        )

    def render(self) -> bytes:
        return generate_latest(self.registry)

    def names(self) -> set[str]:
        """Every metric family name in the registry, which dashboard tests check against."""
        return {m.name for m in self.registry.collect()}
