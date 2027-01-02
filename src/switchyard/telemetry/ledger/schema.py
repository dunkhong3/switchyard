"""The ledger's tables as SQLAlchemy Core objects, matching the latest migration (design section 13.1).

JSON is stored as text and money as integer nanodollars, so Postgres could
replace SQLite without a schema change. A test runs every migration on an
empty database and compares the result with these tables, so the two can
never drift apart.
"""

from __future__ import annotations

from sqlalchemy import (
    BigInteger,
    Column,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    Table,
    Text,
    UniqueConstraint,
)

metadata = MetaData()

requests = Table(
    "requests",
    metadata,
    Column("id", Text, primary_key=True),
    Column("received_at", Text, nullable=False),
    Column("app", Text, nullable=False),
    Column("key_id", Text, nullable=False),
    Column("session_id", Text),
    Column("lease_id", Text),
    Column("inbound", Text, nullable=False),
    Column("requested_model", Text, nullable=False),
    Column("stream", Integer, nullable=False),
    Column("task", Text),
    Column("prompt_family", Text),
    Column("sensitivity", Text, nullable=False),
    Column("policy_name", Text),
    Column("policy_version", Text),
    Column("router_version", Text),
    Column("catalog_version", Text),
    Column("config_hash", Text, nullable=False),
    Column("cache_result", Text, nullable=False),
    Column("final_model", Text),
    Column("status", Text, nullable=False),
    Column("error_code", Text),
    Column("http_status", Integer, nullable=False),
    Column("input_tokens", Integer),
    Column("cached_input_tokens", Integer),
    Column("cache_write_tokens", Integer),
    Column("output_tokens", Integer),
    Column("reasoning_tokens", Integer),
    Column("usage_estimated", Integer, nullable=False, server_default="0"),
    Column("ttft_ms", Integer),
    Column("total_ms", Integer),
    Column("overhead_us", Integer),
    Column("tags_json", Text),
    Column("est_cost_nusd", BigInteger),
    Column("cost_nusd", BigInteger),
    Column("gpu_alloc_nusd", BigInteger),
    Column("cache_savings_nusd", BigInteger),
)
Index("requests_app_time", requests.c.app, requests.c.received_at)
Index("requests_session_time", requests.c.session_id, requests.c.received_at)

decisions = Table(
    "decisions",
    metadata,
    Column("request_id", Text, ForeignKey("requests.id"), primary_key=True),
    Column("trace_json", Text, nullable=False),
    Column("chosen_model", Text),
    Column("plan_type", Text),
    Column("propensity", Float, nullable=False, server_default="1.0"),
    Column("explored", Integer, nullable=False, server_default="0"),
    Column("snapshot_hash", Text, nullable=False),
    # How a session in trouble moved to the strong model, or held it (design section 7.11).
    Column("escalation", Text),
)

verifier_results = Table(
    "verifier_results",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("request_id", Text, ForeignKey("requests.id"), nullable=False),
    Column("step", Integer, nullable=False),
    Column("verifier", Text, nullable=False),
    Column("score", Float, nullable=False),
    Column("passed", Integer),
    Column("details_json", Text),
)

attempts = Table(
    "attempts",
    metadata,
    Column("request_id", Text, ForeignKey("requests.id"), primary_key=True),
    Column("n", Integer, primary_key=True),
    Column("step", Integer, nullable=False, server_default="0"),
    Column("backend_id", Text, nullable=False),
    Column("model", Text, nullable=False),
    Column("started_at", Text, nullable=False),
    Column("ttft_ms", Integer),
    Column("total_ms", Integer),
    Column("status", Text, nullable=False),
    Column("error_class", Text),
    Column("input_tokens", Integer),
    Column("cached_input_tokens", Integer),
    Column("cache_write_tokens", Integer),
    Column("output_tokens", Integer),
    Column("reasoning_tokens", Integer),
    Column("provider_request_id", Text),
    Column("est_cost_nusd", BigInteger),
    Column("cost_nusd", BigInteger),
    Column("cache_savings_nusd", BigInteger),
    Column("gpu_alloc_nusd", BigInteger),
    Column("gpu_seconds", Float),
    Column("energy_j", Float),
    Column("transforms_json", Text),
)

payloads = Table(
    "payloads",
    metadata,
    Column("request_id", Text, ForeignKey("requests.id"), primary_key=True),
    Column("created_at", Text, nullable=False),
    Column("request_zst", LargeBinary),
    Column("response_zst", LargeBinary),
    Column("redacted", Integer, nullable=False, server_default="0"),
)

api_keys = Table(
    "api_keys",
    metadata,
    Column("id", Text, primary_key=True),
    Column("name", Text, nullable=False),
    Column("key_hash", Text, nullable=False),
    Column("default_app", Text, nullable=False),
    Column("allowed_apps_json", Text, nullable=False),
    Column("allowed_models_json", Text, nullable=False),
    Column("budget_ids_json", Text, nullable=False),
    Column("scopes_json", Text, nullable=False),
    Column("created_at", Text, nullable=False),
    Column("revoked_at", Text),
    UniqueConstraint("key_hash", name="api_keys_hash_unique"),
)

# Governance (design section 11). Budget events, approvals, leases, policies
# and the audit log live in a database file of their own, written on a
# dedicated connection rather than through the ledger writer's queue, because
# each one must be on disk before the request or decision it records goes
# ahead (`switchyard.governance.store`). They have their own metadata, so the
# ledger's migrations never create them.
governance_metadata = MetaData()

budgets = Table(
    "budgets",
    governance_metadata,
    Column("id", Text, primary_key=True),
    Column("limit_nusd", BigInteger, nullable=False),
    Column("updated_at", Text, nullable=False),
    Column("updated_by", Text, nullable=False),
)

budget_events = Table(
    "budget_events",
    governance_metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("budget_id", Text, nullable=False),
    Column("request_id", Text),
    Column("kind", Text, nullable=False),
    Column("amount_nusd", BigInteger, nullable=False),
    Column("at", Text, nullable=False),
    Index("budget_events_budget_time", "budget_id", "at"),
)

approvals = Table(
    "approvals",
    governance_metadata,
    Column("id", Text, primary_key=True),
    Column("created_at", Text, nullable=False),
    Column("rule", Text, nullable=False),
    Column("app", Text, nullable=False),
    Column("key_id", Text, nullable=False),
    Column("summary_json", Text, nullable=False),
    Column("scope", Text, nullable=False),
    Column("scope_json", Text),
    Column("fingerprint", Text),
    Column("state", Text, nullable=False),
    Column("expires_at", Text, nullable=False),
    Column("decider", Text),
    Column("decided_at", Text),
    Column("note", Text),
    Column("consumed_by", Text),
    Column("used_nusd", BigInteger, nullable=False, server_default="0"),
)

leases = Table(
    "leases",
    governance_metadata,
    Column("id", Text, primary_key=True),
    Column("app", Text, nullable=False),
    Column("key_id", Text, nullable=False),
    Column("max_nusd", BigInteger, nullable=False),
    Column("created_at", Text, nullable=False),
    Column("expires_at", Text, nullable=False),
    Column("max_requests", Integer),
    Column("purpose", Text),
    Column("allowed_models_json", Text, nullable=False),
    Column("on_exhausted", Text, nullable=False),
    Column("state", Text, nullable=False),
    Column("approval_id", Text),
    Column("closed_at", Text),
    Column("summary_json", Text),
)

policies = Table(
    "policies",
    governance_metadata,
    Column("name", Text, primary_key=True),
    Column("version", Text, primary_key=True),
    Column("stage", Text, nullable=False),
    Column("created_at", Text, nullable=False),
    Column("author", Text, nullable=False),
    Column("config_json", Text, nullable=False),
    Column("router_artifact", Text),
    Column("gate_reports_json", Text),
    Column("approver", Text),
    Column("approved_at", Text),
    Column("previous_live", Text),
)

audit_log = Table(
    "audit_log",
    governance_metadata,
    Column("seq", Integer, primary_key=True),
    Column("at", Text, nullable=False),
    Column("actor", Text, nullable=False),
    Column("action", Text, nullable=False),
    Column("object", Text, nullable=False),
    Column("details_json", Text, nullable=False),
    Column("prev_hash", Text, nullable=False),
    Column("hash", Text, nullable=False),
)

shadow_decisions = Table(
    "shadow_decisions",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("request_id", Text, nullable=False),
    Column("policy", Text, nullable=False),
    Column("version", Text, nullable=False),
    Column("chosen_model", Text),
    Column("agrees", Integer, nullable=False),
    Column("est_cost_nusd", BigInteger),
    Column("at", Text, nullable=False),
)

# Keyed by request and source, so the same feedback sent again replaces itself
# (design section 5.8). It is written directly rather than through the batched
# writer, and it names no foreign key, because it may arrive before its request
# is stored.
feedback = Table(
    "feedback",
    metadata,
    Column("request_id", Text, primary_key=True),
    Column("source", Text, primary_key=True),
    Column("label", Text, nullable=False),
    Column("score", Float),
    Column("reason", Text),
    Column("comment", Text),
    Column("key_id", Text),
    Column("created_at", Text, nullable=False),
)

# The embedding a request was routed with, as float16, so k-NN routers can be
# replayed without embedding again (design section 14.8).
request_embeddings = Table(
    "request_embeddings",
    metadata,
    Column("request_id", Text, primary_key=True),
    Column("model", Text, nullable=False),
    Column("dim", Integer, nullable=False),
    Column("vector", LargeBinary, nullable=False),
    Column("created_at", Text, nullable=False),
    Index("ix_request_embeddings_created_at", "created_at"),
)

# What the gateway keeps between restarts (design sections 9.3, 9.5, 9.6 and
# 13.6), written by the gateway itself every few seconds and when it stops,
# never through the batched writer. Times are ISO-8601 in UTC, and a session's
# per-model prefix state and recent request times are JSON with times in
# seconds since the epoch.
sessions = Table(
    "sessions",
    metadata,
    Column("key", Text, primary_key=True),
    Column("app", Text, nullable=False),
    Column("created_at", Text, nullable=False),
    Column("last_seen_at", Text, nullable=False),
    Column("turns", Integer, nullable=False),
    Column("current_model", Text),
    Column("current_family", Text),
    Column("state_json", Text, nullable=False),
    Index("ix_sessions_last_seen_at", "last_seen_at"),
)

# A session's compaction checkpoints, which hold summaries of what its
# messages said, so they are kept only for apps that store full content.
compactions = Table(
    "compactions",
    metadata,
    Column("session_key", Text, primary_key=True),
    Column("span_start", Integer, primary_key=True),
    Column("span_end", Integer, nullable=False),
    Column("span_hash", Text, nullable=False),
    Column("prompt_version", Text, nullable=False),
    Column("summary", Text, nullable=False),
    Column("created_at", Text, nullable=False),
)

# Cached answers, which are content, so they too are kept only for apps that
# store full content. A semantic entry also keeps its question and its
# embedding as float32, which its guards and its similarity need.
cache_entries = Table(
    "cache_entries",
    metadata,
    Column("key", Text, primary_key=True),
    Column("kind", Text, nullable=False),
    Column("scope", Text),
    Column("app", Text, nullable=False),
    Column("request_id", Text),
    Column("text", Text),
    Column("vector", LargeBinary),
    Column("response", LargeBinary, nullable=False),
    Column("size", Integer, nullable=False),
    Column("created_at", Text, nullable=False),
    Index("ix_cache_entries_created_at", "created_at"),
)

# Logins to the admin pages, by a SHA-256 hash of the session token, because
# the token itself is a credential that only the browser's cookie holds.
ui_sessions = Table(
    "ui_sessions",
    metadata,
    Column("token_hash", Text, primary_key=True),
    Column("key_id", Text, nullable=False),
    Column("csrf", Text, nullable=False),
    Column("expires_at", Text, nullable=False),
)

# Small learned or daily values by name, such as what the judge's audits spent today.
gateway_state = Table(
    "gateway_state",
    metadata,
    Column("name", Text, primary_key=True),
    Column("value_json", Text, nullable=False),
    Column("updated_at", Text, nullable=False),
)

# What the gateway knows a role by when its app does not name it (ADR 0056). The runs are keyed
# hashes of three words each, as 64-bit numbers, so no text of a prompt is in them, and `used` says
# which role came last.
prompt_roles = Table(
    "prompt_roles",
    metadata,
    Column("app", Text, primary_key=True),
    Column("role", Text, primary_key=True),
    Column("tools", Text, nullable=False),
    Column("runs", LargeBinary, nullable=False),
    Column("state_json", Text, nullable=False),
    Column("used", Integer, nullable=False),
)

# Inserted in this order inside one transaction, so foreign keys always resolve.
TABLE_ORDER: tuple[Table, ...] = (requests, attempts, payloads)
TABLES: dict[str, Table] = {t.name: t for t in metadata.sorted_tables}
