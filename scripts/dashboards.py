"""Write the Grafana dashboards of design section 13.5 into `deploy/grafana/dashboards/`.

Each dashboard is a list of panels, and each panel is a title, a unit and
one or more PromQL queries, which is the query language of Prometheus, so the
JSON files are generated here rather than edited by hand, and a test checks
that the committed files match this script and that every metric they query
exists. The fleet panels read vLLM's own metrics, which Prometheus scrapes
from each vLLM server, and the rest read the gateway's.

Run it with `uv run python scripts/dashboards.py` after changing a panel.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deploy" / "grafana" / "dashboards"
PROMETHEUS = {"type": "prometheus", "uid": "prometheus"}
RATE = "5m"


@dataclass(frozen=True)
class Panel:
    title: str
    unit: str
    queries: tuple[tuple[str, str], ...]
    kind: str = "timeseries"


def q(expr: str, legend: str = "") -> tuple[str, str]:
    return expr, legend


def share(numerator: str, denominator: str) -> str:
    """A ratio that stays defined while nothing happens, instead of dividing by zero."""
    return f"({numerator}) / clamp_min({denominator}, 1e-9)"


def quantile(p: float, histogram: str, by: str = "") -> str:
    labels = f"le, {by}" if by else "le"
    return f"histogram_quantile({p}, sum by ({labels}) (rate({histogram}_bucket[{RATE}])))"


REQUESTS = f"sum(rate(switchyard_requests_total[{RATE}]))"

DASHBOARDS: dict[str, tuple[str, list[Panel]]] = {
    "overview": (
        "Overview",
        [
            Panel("Requests per second", "reqps", (q(REQUESTS, "requests"),)),
            Panel(
                "Error rate",
                "percentunit",
                (
                    q(
                        share(
                            f'sum(rate(switchyard_requests_total{{status="error"}}[{RATE}]))',
                            REQUESTS,
                        ),
                        "errors",
                    ),
                ),
            ),
            Panel(
                "Latency",
                "s",
                (
                    q(quantile(0.5, "switchyard_request_duration_seconds"), "p50"),
                    q(quantile(0.95, "switchyard_request_duration_seconds"), "p95"),
                ),
            ),
            Panel(
                "Cost per hour",
                "currencyUSD",
                (q("sum by (kind) (rate(switchyard_cost_usd_total[1h])) * 3600", "{{kind}}"),),
            ),
            Panel(
                "Cache savings per hour",
                "currencyUSD",
                (q("sum(rate(switchyard_cache_savings_usd_total[1h])) * 3600", "savings"),),
            ),
            Panel(
                "Local versus API share",
                "percentunit",
                (
                    q(
                        f"sum by (location) (rate(switchyard_requests_total[{RATE}]))"
                        f" / on() group_left() clamp_min({REQUESTS}, 1e-9)",
                        "{{location}}",
                    ),
                ),
            ),
        ],
    ),
    "routing": (
        "Routing",
        [
            Panel(
                "Decisions by model",
                "ops",
                (q(f"sum by (model) (rate(switchyard_decisions_total[{RATE}]))", "{{model}}"),),
            ),
            Panel(
                "Decisions by task",
                "ops",
                (q(f"sum by (task) (rate(switchyard_decisions_total[{RATE}]))", "{{task}}"),),
            ),
            Panel(
                "Cascade escalations",
                "ops",
                (
                    q(
                        "sum by (task, from_model)"
                        f" (rate(switchyard_cascade_escalations_total[{RATE}]))",
                        "{{task}} from {{from_model}}",
                    ),
                ),
            ),
            Panel(
                "Quality floor unmet",
                "percentunit",
                tuple(
                    q(
                        share(
                            f'sum(rate(switchyard_degraded_total{{reason="{reason}"}}[{RATE}]))',
                            f"sum(rate(switchyard_decisions_total[{RATE}]))",
                        ),
                        reason,
                    )
                    for reason in ("floor_unmet", "floor_unproved")
                ),
            ),
            Panel("Lambda per app", "none", (q("switchyard_lambda", "{{app}}"),)),
            Panel(
                "Solved share when a role left a worse model",
                "percentunit",
                (
                    q(
                        "switchyard_role_left_solved_ratio",
                        "{{model}}, {{app}} {{task}} {{prompt_family}}",
                    ),
                ),
            ),
            Panel(
                "Share of an app's last sessions with a role never seen before",
                "percentunit",
                (q("switchyard_new_roles_ratio", "{{app}}"),),
            ),
            Panel(
                "Exploration rate",
                "percentunit",
                (
                    q(
                        share(
                            f"sum by (policy) (rate(switchyard_explorations_total[{RATE}]))",
                            f"sum by (policy) (rate(switchyard_decisions_total[{RATE}]))",
                        ),
                        "{{policy}}",
                    ),
                ),
            ),
            Panel(
                "Decision time p95",
                "s",
                (q(quantile(0.95, "switchyard_decision_seconds", "policy"), "{{policy}}"),),
            ),
        ],
    ),
    "budgets": (
        "Budgets",
        [
            Panel(
                "Spend against the pacing curve",
                "percentunit",
                (
                    q("switchyard_budget_spend_ratio", "{{budget}} spent"),
                    q("switchyard_budget_pace_ratio", "{{budget}} pace"),
                ),
            ),
            Panel(
                "Approvals pending",
                "none",
                (q("switchyard_approvals_pending", "pending"),),
                kind="stat",
            ),
            Panel(
                "Cash spend per hour by app",
                "currencyUSD",
                (
                    q(
                        'sum by (app) (rate(switchyard_cost_usd_total{kind="cash"}[1h])) * 3600',
                        "{{app}}",
                    ),
                ),
            ),
        ],
    ),
    "local-fleet": (
        "Local fleet",
        [
            Panel(
                "Queue depth",
                "none",
                (
                    q("switchyard_backend_queue_depth", "{{backend}}"),
                    q("sum by (instance) (vllm:num_requests_waiting)", "vLLM {{instance}}"),
                ),
            ),
            Panel(
                "KV-cache use",
                "percentunit",
                (
                    q("switchyard_backend_kv_cache_usage", "{{backend}}"),
                    q("max by (instance) (vllm:kv_cache_usage_perc)", "vLLM {{instance}}"),
                ),
            ),
            Panel(
                "Prefix-cache hit rate",
                "percentunit",
                (
                    q(
                        share(
                            f"sum by (instance) (rate(vllm:prefix_cache_hits_total[{RATE}]))",
                            f"sum by (instance) (rate(vllm:prefix_cache_queries_total[{RATE}]))",
                        ),
                        "{{instance}}",
                    ),
                ),
            ),
            Panel(
                "Time to first token p95",
                "s",
                (
                    q(
                        quantile(0.95, "vllm:time_to_first_token_seconds", "model_name"),
                        "{{model_name}}",
                    ),
                ),
            ),
            Panel(
                "Time per output token p95",
                "s",
                (
                    q(
                        quantile(0.95, "vllm:inter_token_latency_seconds", "model_name"),
                        "{{model_name}}",
                    ),
                ),
            ),
            Panel(
                "Preemptions",
                "ops",
                (
                    q(
                        f"sum by (instance) (rate(vllm:num_preemptions_total[{RATE}]))",
                        "{{instance}}",
                    ),
                ),
            ),
            Panel(
                "Residency (0 not loaded, 1 asleep, 2 awake)",
                "none",
                (q("switchyard_backend_residency", "{{backend}} {{model}}"),),
            ),
            Panel("GPU power", "watt", (q("switchyard_gpu_power_watts", "GPU {{gpu}}"),)),
        ],
    ),
    "providers": (
        "Providers",
        [
            Panel(
                "Time to first token p95 by model",
                "s",
                (q(quantile(0.95, "switchyard_ttft_seconds", "model"), "{{model}}"),),
            ),
            Panel(
                "Request time p95 by model",
                "s",
                (
                    q(
                        quantile(0.95, "switchyard_request_duration_seconds", "model"),
                        "{{model}}",
                    ),
                ),
            ),
            Panel(
                "Error classes",
                "ops",
                (
                    q(
                        f"sum by (backend, reason) (rate(switchyard_retries_total[{RATE}]))",
                        "retry {{backend}} {{reason}}",
                    ),
                    q(
                        f"sum by (backend, reason) (rate(switchyard_fallbacks_total[{RATE}]))",
                        "fallback {{backend}} {{reason}}",
                    ),
                ),
            ),
            Panel(
                "Breaker states (0 closed, 1 half-open, 2 open)",
                "none",
                (q("switchyard_breaker_state", "{{backend}} {{model}}"),),
            ),
            Panel(
                "Rate-limit headroom",
                "none",
                (q("switchyard_ratelimit_remaining", "{{provider}} {{model}} {{kind}}"),),
            ),
        ],
    ),
    "gateway": (
        "Gateway",
        [
            Panel(
                "Overhead p95 by stage",
                "s",
                (q(quantile(0.95, "switchyard_overhead_seconds", "stage"), "{{stage}}"),),
            ),
            Panel("Event-loop lag", "s", (q("switchyard_event_loop_lag_seconds", "lag"),)),
            Panel(
                "Token-estimate error p95",
                "percentunit",
                (
                    q(
                        quantile(0.95, "switchyard_token_estimate_error_ratio", "model"),
                        "{{model}}",
                    ),
                ),
            ),
            Panel(
                "Response cache hit rate",
                "percentunit",
                (
                    q(
                        share(
                            "sum by (type) (rate(switchyard_response_cache_total"
                            f'{{result="hit"}}[{RATE}]))',
                            f"sum by (type) (rate(switchyard_response_cache_total[{RATE}]))",
                        ),
                        "{{type}}",
                    ),
                ),
            ),
            Panel(
                "Context transforms",
                "ops",
                (
                    q(
                        f"sum by (kind) (rate(switchyard_context_transforms_total[{RATE}]))",
                        "{{kind}}",
                    ),
                ),
            ),
            Panel(
                "Tokens by kind",
                "ops",
                (q(f"sum by (kind) (rate(switchyard_tokens_total[{RATE}]))", "{{kind}}"),),
            ),
            Panel(
                "Loop-guard trips",
                "ops",
                (q(f"sum by (app) (rate(switchyard_loop_detected_total[{RATE}]))", "{{app}}"),),
            ),
            Panel(
                "Ledger rows dropped",
                "ops",
                (
                    q(
                        f"sum by (table) (rate(switchyard_ledger_dropped_rows_total[{RATE}]))",
                        "{{table}}",
                    ),
                ),
            ),
            Panel(
                "Config reload failures",
                "none",
                (q("switchyard_config_reload_failures_total", "failures"),),
                kind="stat",
            ),
        ],
    ),
}


def panel_json(panel: Panel, index: int) -> dict[str, object]:
    width = 12
    return {
        "id": index + 1,
        "type": panel.kind,
        "title": panel.title,
        "datasource": PROMETHEUS,
        "gridPos": {"h": 8, "w": width, "x": (index % 2) * width, "y": (index // 2) * 8},
        "fieldConfig": {"defaults": {"unit": panel.unit}, "overrides": []},
        "options": {},
        "targets": [
            {
                "refId": chr(ord("A") + n),
                "datasource": PROMETHEUS,
                "expr": expr,
                "legendFormat": legend,
            }
            for n, (expr, legend) in enumerate(panel.queries)
        ],
    }


def dashboard_json(slug: str, title: str, panels: list[Panel]) -> dict[str, object]:
    return {
        "uid": f"switchyard-{slug}",
        "title": f"Switchyard {title}",
        "tags": ["switchyard"],
        "timezone": "browser",
        "schemaVersion": 39,
        "version": 1,
        "refresh": "30s",
        "time": {"from": "now-6h", "to": "now"},
        "panels": [panel_json(p, i) for i, p in enumerate(panels)],
    }


def render() -> dict[str, str]:
    """Each dashboard's file name and its JSON text."""
    return {
        f"{slug}.json": json.dumps(dashboard_json(slug, title, panels), indent=2) + "\n"
        for slug, (title, panels) in DASHBOARDS.items()
    }


def main(out: Path = OUT) -> int:
    out.mkdir(parents=True, exist_ok=True)
    for name, text in render().items():
        (out / name).write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
