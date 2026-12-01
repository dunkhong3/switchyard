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

# Inserted in this order inside one transaction, so foreign keys always resolve.
TABLE_ORDER: tuple[Table, ...] = (requests, attempts, payloads)
TABLES: dict[str, Table] = {t.name: t for t in metadata.sorted_tables}
