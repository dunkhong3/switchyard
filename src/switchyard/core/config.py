"""The deployment config schema (design section 18.3).

One YAML file holds every deployment choice, which are providers, enabled
models, apps, policies, budgets and limits, and this module describes its
shape with Pydantic so that a typo fails loudly at startup. Defaults here
match the complete example in the design, so a missing section means the
documented default. Loading, interpolation and overrides live in
`core.config_load`.
"""

from __future__ import annotations

from typing import Any, Literal, cast
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
# Top-level names reserved by RFC 2606 and RFC 6761, which never reach a real
# service, so a provider there cannot cost money.
RESERVED_SUFFIXES = (".test", ".example", ".invalid", ".localhost")

Sensitivity = Literal["public", "internal", "private"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class ServerConfig(_Strict):
    host: str = "127.0.0.1"
    port: int = 8088
    allow_remote: bool = False
    behind_tls_proxy: bool = False
    tls_certfile: str | None = None
    tls_keyfile: str | None = None
    # Whether a change to the config or catalog that a running gateway cannot apply
    # restarts it, which keeps its state (ADR 0029), or waits for a manual restart.
    restart_on_config_change: bool = True


class AuthConfig(_Strict):
    mode: Literal["keys", "none"] = "keys"


class RetentionDays(_Strict):
    requests: int = 180
    payloads: int = 30
    embeddings: int = 180


class NightlyConfig(_Strict):
    """The nightly job that exports, prunes, vacuums and writes the daily summary (section 13.7)."""

    enabled: bool = True
    hour_utc: int = Field(default=3, ge=0, le=23)
    export_dir: str = "var/exports"
    reports_dir: str = "var/reports/daily"
    # Post each summary to `approvals.notify.webhook_url`, signed like approval notices.
    post_summary: bool = False


class StorageConfig(_Strict):
    db_url: str = "sqlite+aiosqlite:///var/switchyard.db"
    retention_days: RetentionDays = Field(default_factory=RetentionDays)
    # Off only for benchmarks such as E1, which measure what writing the ledger costs.
    ledger: bool = True
    nightly: NightlyConfig = Field(default_factory=NightlyConfig)
    # How often the gateway saves its sessions, caches and daily counters, which a
    # restart then keeps, and which it saves only while the ledger is on.
    state_flush_s: float = Field(default=5.0, gt=0)


class MetricsConfig(_Strict):
    enabled: bool = True
    bearer_token: SecretStr | None = None
    # How often the state gauges, such as budget spend and backend queues, are set.
    refresh_s: float = Field(default=5.0, gt=0)


class TracingConfig(_Strict):
    enabled: bool = False
    otlp_endpoint: str | None = None
    sample_ratio: float = 1.0


class LoggingConfig(_Strict):
    level: str = "info"
    content: bool = False
    file: str | None = "var/logs/switchyard.log"


class TelemetryConfig(_Strict):
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    tracing: TracingConfig = Field(default_factory=TracingConfig)
    capture_content: bool = False
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


class PaymentConfig(_Strict):
    mode: Literal["owned", "rented_hourly", "serverless"] = "owned"
    active_watts: float = 0.0
    idle_watts: float = 0.0
    usd_per_kwh: float = 0.0
    fixed_usd_per_hour: float = 0.0
    usd_per_second: float = 0.0
    cold_start_s: float = 0.0


class RateLimitConfig(_Strict):
    rpm: int | None = None
    tpm: int | None = None


class ProviderConfig(_Strict):
    id: str
    kind: Literal["fake", "openai_compat", "openai_responses", "anthropic"]
    enabled: bool = True
    profile: str | None = None
    profile_file: str | None = None
    base_url: str | None = None
    api_key: SecretStr | None = None
    local: bool = False
    gpu_ids: list[int] = Field(default_factory=lambda: list[int]())
    metrics_url: str | None = None
    max_inflight: int | None = None
    max_queue: int | None = None
    payment: PaymentConfig | None = None
    rate_limits: RateLimitConfig = Field(default_factory=RateLimitConfig)
    simulate_paid: bool = False
    pass_eval_metadata: bool = False
    headers: dict[str, str] = Field(default_factory=lambda: dict[str, str]())
    residency_group: str | None = None
    seed: int | None = None

    @property
    def paid(self) -> bool:
        """Whether a call costs money, which is never true of a fake, a local backend, a
        server on this machine or a reserved test domain, unless `simulate_paid` says
        so to test the spend guard."""
        if self.simulate_paid:
            return True
        if self.kind == "fake" or self.local:
            return False
        host = urlsplit(self.base_url or "").hostname or ""
        return host not in LOOPBACK_HOSTS and not host.endswith(RESERVED_SUFFIXES)


class ModelBinding(_Strict):
    id: str
    provider: str
    upstream: str | None = None
    enabled: bool = True
    overrides: dict[str, Any] = Field(default_factory=lambda: dict[str, Any]())


class AppCacheConfig(_Strict):
    exact: bool = True
    semantic: bool = False


RETIRED_EXPLORATION = ("explore_margin", "daily_budget_usd")


class ExplorationConfig(_Strict):
    """How an app that sets `explore` tries cheaper models (design section 7.9, ADR 0049).

    About `epsilon` of a role's sessions go, whole, to a model that costs less
    than the one that serves the role and has not proved itself on it yet, and
    a model that has failed the role `max_failures` times is not tried again.
    """

    epsilon: float = Field(default=0.10, ge=0.0, le=0.25)
    max_failures: float = Field(default=2.0, gt=0.0)

    @model_validator(mode="before")
    @classmethod
    def _without_retired(cls, raw: Any) -> Any:
        """Leave out two settings that v1.1.0 had, so a config that still names them loads. They
        limited what exploration cost, which is nothing now that it only tries cheaper models."""
        if isinstance(raw, dict):
            found = cast(dict[str, Any], raw)
            return {k: v for k, v in found.items() if k not in RETIRED_EXPLORATION}
        return raw


class HedgeConfig(_Strict):
    enabled: bool = False
    after_ms: int | None = None
    max_extra_cost_usd_per_day: float = 0.0


class ClientLimitsConfig(_Strict):
    rpm: int | None = 120
    tpm: int | None = 400_000
    concurrent: int | None = 32


class AliasConfig(_Strict):
    target: str
    reference_model: str | None = None


class FinishCheckConfig(_Strict):
    """The check that runs when a session is about to end (design section 7.11).

    `model` reads the whole conversation and the final answer with `rubric`,
    and says whether everything the agent was asked to do has been done.
    `effort` is how hard it thinks first, where None has it answer at once.
    """

    model: str
    rubric: Literal["finish_v1", "finish_v2"] = "finish_v1"
    effort: Literal["low", "medium", "high"] | None = None
    max_output_tokens: int = Field(default=8192, ge=256)


class EscalationConfig(_Strict):
    """When an agent session moves to the strong model and how long it stays (design section 7.11).

    Each threshold counts one trouble signal over the session's conversation,
    and None turns that signal off. `finish_check` moves the session when it
    is about to end with something left undone, and None turns that off too.
    `model` None moves the session to the candidate with the highest predicted
    quality, and `hold_steps` None keeps it there for the rest of the session.
    """

    enabled: bool = False
    model: str | None = None
    tool_errors: int | None = Field(default=2, ge=1)
    invalid_calls: int | None = Field(default=1, ge=1)
    repeated_calls: int | None = Field(default=2, ge=1)
    retries: int | None = Field(default=2, ge=1)
    expected_steps: int = Field(default=20, ge=1)
    steps_factor: float | None = Field(default=2.0, gt=1.0)
    finish_check: FinishCheckConfig | None = None
    hold_steps: int | None = Field(default=None, ge=1)


class AppConfig(_Strict):
    """Every setting an app can have, after `apps.default` has been merged in."""

    policy: str = "economy"
    quality_floor: float = 0.85
    floor_strict: bool = False
    # The model that the app settles for where none reaches its floor, and the dearest one that the
    # router serves on a guess. None takes the cheapest that is likely before there are any labels,
    # and a dearer one has the router look further for a model that reaches the floor.
    reference_model: str | None = None
    quality_margin: float = 0.02
    max_cost_usd: float = 0.25
    latency_slo_ms: int = 20_000
    sensitivity: Sensitivity = "internal"
    allowed_providers: list[str] | None = None
    allowed_models: list[str] = Field(default_factory=lambda: ["*"])
    pii_action: Literal["upgrade", "off"] = "upgrade"
    allow_context_transform: bool = False
    reasoning_required: bool = False
    cascade: Literal["auto", "off", "force"] = "auto"
    cascade_streaming: Literal["skip", "buffer"] = "skip"
    cache: AppCacheConfig = Field(default_factory=AppCacheConfig)
    store_content: Literal["full", "redacted", "none"] = "full"
    payload_retention_days: int = 30
    publishable: bool = False
    capture: bool = False
    default_max_output_tokens: int = 4096
    default_max_output_tokens_reasoning: int = 32_768
    on_no_feasible: Literal["error", "relax_cost_cap", "relax_latency"] = "error"
    switch_margin: float = 0.01
    # Prompt-cache breakpoints and cache keys the gateway adds (section 9.4), which E6 turns off.
    cache_plans: bool = True
    kappa_consistency: float = 0.0
    explore: bool = False
    exploration: ExplorationConfig = Field(default_factory=ExplorationConfig)
    hedge: HedgeConfig = Field(default_factory=HedgeConfig)
    priority: Literal["low", "normal", "high"] = "normal"
    limits: ClientLimitsConfig = Field(default_factory=ClientLimitsConfig)
    budgets: list[str] = Field(default_factory=lambda: list[str]())
    # None takes `approvals.default_mode` (design section 11.3).
    approval_mode: Literal["fail_fast", "hold", "degrade"] | None = None
    aliases: dict[str, AliasConfig] = Field(default_factory=lambda: dict[str, AliasConfig]())
    content_filter_fallback: bool = False
    judge_audit: bool = True
    loop_guard: bool = True
    # Moving a struggling agent session to the strong model (design section 7.11).
    escalation: EscalationConfig = Field(default_factory=EscalationConfig)


class LambdaConfig(_Strict):
    init: float = 40.0
    min: float = 1.0
    max: float = 5000.0


class CascadeStepConfig(_Strict):
    model: str
    verifiers: list[str] = Field(default_factory=lambda: list[str]())
    threshold: float | None = None


class RuleConfig(_Strict):
    when: dict[str, Any] = Field(default_factory=lambda: dict[str, Any]())
    model: str | None = None
    policy: str | None = None


class PolicyConfig(_Strict):
    type: Literal["fixed", "rules", "utility", "economy", "quality", "ladder", "cascade", "bandit"]
    # The promoted router, which falls back to the catalog prior until one is promoted.
    predictor: str = "live"
    lambda_: LambdaConfig = Field(default_factory=LambdaConfig, alias="lambda")
    mu: float = 0.5
    z: float = 1.0
    local_only: bool = False
    model: str | None = None
    fallbacks: list[str] = Field(default_factory=lambda: list[str]())
    rules: list[RuleConfig] = Field(default_factory=lambda: list[RuleConfig]())
    default: str | None = None
    steps: list[CascadeStepConfig] = Field(default_factory=lambda: list[CascadeStepConfig]())
    thresholds: dict[str, float] = Field(default_factory=lambda: dict[str, float]())
    base: str | None = None
    candidates: list[str] | None = None
    # A bandit's posterior version under `artifacts/routers/lin_ts/<policy>/`, which the
    # nightly job writes, and without which the bandit ranks like its base (section 7.9).
    posterior: str | None = None


# Fields added after policies were first versioned, left out of the version while
# unset, so adding them did not change the version of any existing policy.
_UNVERSIONED_WHEN_UNSET = ("posterior",)


def versioned(dumped: dict[str, Any]) -> dict[str, Any]:
    """A dumped policy config as its version hash sees it."""
    return {k: v for k, v in dumped.items() if not (k in _UNVERSIONED_WHEN_UNSET and v is None)}


class MicroBatchConfig(_Strict):
    max_items: int = 16
    max_wait_ms: float = 2.0


class EmbedderConfig(_Strict):
    model: str = "BAAI/bge-small-en-v1.5"
    threads: int = 2
    micro_batch: MicroBatchConfig = Field(default_factory=MicroBatchConfig)
    cache_size: int = 50_000


class KnnConfig(_Strict):
    k: int = 32
    temperature: float = 0.05
    kappa: float = 4.0
    ood_similarity: float = 0.6


class PriorConfig(_Strict):
    """How much evidence makes the prior predictor trust a prompt family's own record (section 7.5).

    `count` says whether a session's labels count as one, because its steps
    share one outcome, or each on its own. A family's own record on a task is
    used once it has `family_min` of those, and with a `family_certainty` of
    'own' the estimate is then only as certain as that record, where 'task'
    lends it the certainty of every label of the task (ADR 0044).

    Old labels fade, because a model may get worse or better. Only a model's
    last `max_labels` on each role count, where a role is a prompt family on
    one task, and only those on an answer from the last `max_age_days` days,
    and None sets no limit (ADR 0054). A label also stops counting once its
    request is pruned, which `storage.retention_days.requests` sets.
    """

    count: Literal["session", "request"] = "session"
    family_min: int = Field(default=1, ge=1)
    family_certainty: Literal["own", "task"] = "own"
    max_labels: int | None = Field(default=30, ge=1)
    max_age_days: int | None = Field(default=90, ge=1)


class ServingConfig(_Strict):
    """What a model must show before it serves a role under a quality floor (section 7.6, ADR 0053).

    With a `proof` of 'own' a model meets the floor only with labels of its
    own on the role, where 'any' lets the catalog's guess meet it. One whose
    predicted quality is at least `start`, which the router moves to within
    0.05 of the app's own floor, is likely to meet it, and the cheapest of all
    these serves. With a `start` of None no model is likely, and until one
    meets the floor the one with the highest predicted quality serves.

    `below_reference` is how far under its reference model's predicted quality
    an app's floor drops once labels have ruled that model out and no model is
    left that meets the floor or is likely to. None leaves the reference model
    out of it, so that the floor never drops and a model that meets it goes
    ahead of every likely one, which is the rule of `v1.2.0`.
    """

    proof: Literal["own", "any"] = "own"
    start: float | None = Field(default=0.80, ge=0.0, le=1.0)
    below_reference: float | None = Field(default=0.06, ge=0.0, le=1.0)


class RouterConfig(_Strict):
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    artifacts_dir: str = "artifacts/routers"
    task_classifier: str = "tasks@v1"
    prior: PriorConfig = Field(default_factory=PriorConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)
    knn: KnnConfig = Field(default_factory=KnnConfig)


class SafetyMarginConfig(_Strict):
    ratio: float = 0.02
    tokens: int = 64


class CompactionConfig(_Strict):
    compact_at: float = 0.6
    chunk_tokens: int = 8192
    summary_tokens: int = 512
    compactor_model: str = "fake/small"


class ContextConfig(_Strict):
    safety_margin: SafetyMarginConfig = Field(default_factory=SafetyMarginConfig)
    keep_recent_turns: int = 2
    pin_first_user: bool = True
    transformed_quality_penalty: float = 0.05
    compaction: CompactionConfig = Field(default_factory=CompactionConfig)


class SessionsConfig(_Strict):
    implicit_ttl_s: int = 1800
    explicit_ttl_s: int = 86_400
    max_in_memory: int = 10_000
    inherit_lease_in_session: bool = False


class ExactCacheConfig(_Strict):
    ttl_s: int = 86_400
    max_mb: int = 512


class SemanticCacheConfig(_Strict):
    ttl_s: int = 21_600
    threshold: float = 0.97


class CacheConfig(_Strict):
    exact: ExactCacheConfig = Field(default_factory=ExactCacheConfig)
    semantic: SemanticCacheConfig = Field(default_factory=SemanticCacheConfig)


class PacingConfig(_Strict):
    interval_s: int = 60
    # The design's gain of 2 drove lambda round a cycle in simulation (ADR 0023).
    eta: float = 0.5
    soft_lambda_multiplier: float = 1.5


class BudgetConfig(_Strict):
    id: str
    scope: str
    period: Literal["day", "week", "month", "lease"] = "month"
    limit_usd: float = Field(ge=0.0)
    soft_limit_pct: float = 80.0
    on_soft: Literal["notify", "raise_lambda"] = "notify"
    on_hard: Literal["local_only", "require_approval", "block"] = "local_only"
    count_local: bool = False
    count_synthetic: bool = False
    timezone: str = "America/Los_Angeles"


class ApprovalRuleConfig(_Strict):
    name: str
    when: dict[str, Any] = Field(default_factory=lambda: dict[str, Any]())
    action: Literal["require_approval"] = "require_approval"


class NotifyConfig(_Strict):
    webhook_url: str | None = None
    format: Literal["ntfy", "slack", "generic"] = "ntfy"
    hmac_secret: SecretStr | None = None


class ApprovalsConfig(_Strict):
    default_mode: Literal["fail_fast", "hold", "degrade"] = "fail_fast"
    hold_max_s: int = 120
    expiry_s: int = 3600
    include_preview: bool = False
    rules: list[ApprovalRuleConfig] = Field(default_factory=lambda: list[ApprovalRuleConfig]())
    notify: NotifyConfig = Field(default_factory=NotifyConfig)


class LeasesConfig(_Strict):
    max_ttl_s: int = 86_400
    default_on_exhausted: Literal["local_only", "require_approval", "error"] = "local_only"


class CanaryConfig(_Strict):
    share: float = Field(default=0.10, ge=0.0, le=1.0)


class TimeoutSet(_Strict):
    connect_s: float = 5.0
    ttft_s: float = 60.0
    ttft_reasoning_s: float = 300.0
    idle_s: float = 60.0
    attempt_s: float = 600.0


def _local_timeouts() -> TimeoutSet:
    return TimeoutSet(connect_s=2.0, ttft_s=30.0, ttft_reasoning_s=300.0, idle_s=30.0)


class TimeoutsConfig(_Strict):
    local: TimeoutSet = Field(default_factory=_local_timeouts)
    api: TimeoutSet = Field(default_factory=TimeoutSet)


class RetriesConfig(_Strict):
    max_same_backend: int = 2
    base_ms: float = 200.0
    cap_ms: float = 5000.0
    budget_ratio: float = 0.10


class BreakerConfig(_Strict):
    window_s: float = 60.0
    window_calls: int = 50
    failure_rate: float = 0.5
    min_calls: int = 10
    consecutive: int = 5
    open_s: float = 30.0
    max_open_s: float = 300.0
    failed_probes: int = 3


class AdmissionConfig(_Strict):
    global_max_inflight: int = 512
    shed_loop_lag_ms: float = 200.0


class SizeLimitsConfig(_Strict):
    max_body_mb: float = 20.0
    max_messages: int = 2000
    max_tools: int = 256
    max_message_mb: float = 2.0
    # The most answers one request may ask for with `n`, each of which is a paid call.
    max_n: int = Field(default=16, ge=1, le=128)


class LoopGuardConfig(_Strict):
    repeat_count: int = 5
    window_s: float = 60.0
    max_turns_per_session: int = 200
    max_requests_per_minute: int = 60


class ReliabilityConfig(_Strict):
    timeouts: TimeoutsConfig = Field(default_factory=TimeoutsConfig)
    retries: RetriesConfig = Field(default_factory=RetriesConfig)
    breaker: BreakerConfig = Field(default_factory=BreakerConfig)
    admission: AdmissionConfig = Field(default_factory=AdmissionConfig)
    limits: SizeLimitsConfig = Field(default_factory=SizeLimitsConfig)
    loop_guard: LoopGuardConfig = Field(default_factory=LoopGuardConfig)


class CongestionConfig(_Strict):
    pi0: float = 0.0


class ResidencyConfig(_Strict):
    enabled: bool = False
    window_s: float = 600.0
    max_drain_s: float = 30.0
    default_wake_s: float = 10.0


class ReplicaConfig(_Strict):
    w_prefix: float | None = None
    w_load: float = 1.0


class CapacityConfig(_Strict):
    enabled: bool = False
    mode: Literal["manual", "script"] = "manual"
    idle_minutes: int = 20
    margin_usd_per_hour: float = 0.10
    start_script: str = "deploy/capacity/start.sh"
    stop_script: str = "deploy/capacity/stop.sh"
    reference_model: str | None = None
    check_interval_s: float = 60.0


class LocalConfig(_Strict):
    scrape_interval_s: float = 1.0
    health_interval_s: float = 5.0
    congestion_price: CongestionConfig = Field(default_factory=CongestionConfig)
    residency: ResidencyConfig = Field(default_factory=ResidencyConfig)
    replicas: ReplicaConfig = Field(default_factory=ReplicaConfig)
    capacity: CapacityConfig = Field(default_factory=CapacityConfig)


class JudgeConfig(_Strict):
    model: str = "fake/large"
    # 'v3' also reads a request's tools and response format, 'v2' its instructions and tool
    # results, and 'v1' only its last user message.
    rubric_version: str = "v3"
    local_model_for_private: str = "fake/small"


class BootstrapConfig(_Strict):
    max_usd: float = 25.0
    items_per_family: int = 500
    pilot_items: int = 50
    # The router gate's calibration limit on templates a router never saw (ADR 0017).
    ece_max_unseen: float = Field(default=0.10, gt=0.0, le=1.0)


class EvalsConfig(_Strict):
    results_dir: str = "results"
    response_cache: str = "results/cache/responses.sqlite"
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    judge_audit_rate: float = 0.02
    judge_audit_daily_usd: float = 0.50
    bootstrap: BootstrapConfig = Field(default_factory=BootstrapConfig)


class LifecycleConfig(_Strict):
    promotion: Literal["auto", "manual"] = "auto"
    canary: CanaryConfig = Field(default_factory=CanaryConfig)
    refresh_s: float = 5.0


class SwitchyardConfig(_Strict):
    version: int = 1
    seed: int = 1234
    server: ServerConfig = Field(default_factory=ServerConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)
    catalog: str = "catalog/models.yaml"
    providers: list[ProviderConfig] = Field(default_factory=lambda: list[ProviderConfig]())
    models: list[ModelBinding] = Field(default_factory=lambda: list[ModelBinding]())
    apps: dict[str, dict[str, Any]] = Field(default_factory=lambda: {"default": {}})
    policies: dict[str, PolicyConfig] = Field(default_factory=lambda: dict[str, PolicyConfig]())
    router: RouterConfig = Field(default_factory=RouterConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    sessions: SessionsConfig = Field(default_factory=SessionsConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    pacing: PacingConfig = Field(default_factory=PacingConfig)
    budgets: list[BudgetConfig] = Field(default_factory=lambda: list[BudgetConfig]())
    approvals: ApprovalsConfig = Field(default_factory=ApprovalsConfig)
    leases: LeasesConfig = Field(default_factory=LeasesConfig)
    reliability: ReliabilityConfig = Field(default_factory=ReliabilityConfig)
    local: LocalConfig = Field(default_factory=LocalConfig)
    evals: EvalsConfig = Field(default_factory=EvalsConfig)
    lifecycle: LifecycleConfig = Field(default_factory=LifecycleConfig)

    def provider(self, provider_id: str) -> ProviderConfig | None:
        return next((p for p in self.providers if p.id == provider_id), None)

    def binding(self, model_id: str) -> ModelBinding | None:
        return next((m for m in self.models if m.id == model_id), None)

    def bindings_for(self, model_id: str) -> list[ModelBinding]:
        """Every binding of a model, which is more than one when replicas serve it (design section 10.6)."""
        return [m for m in self.models if m.id == model_id]
