"""The first ledger tables, for requests, attempts, payloads and API keys (M1).

Revision ID: 0001
Revises:
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "requests",
        sa.Column("id", sa.Text, primary_key=True),
        sa.Column("received_at", sa.Text, nullable=False),
        sa.Column("app", sa.Text, nullable=False),
        sa.Column("key_id", sa.Text, nullable=False),
        sa.Column("session_id", sa.Text),
        sa.Column("lease_id", sa.Text),
        sa.Column("inbound", sa.Text, nullable=False),
        sa.Column("requested_model", sa.Text, nullable=False),
        sa.Column("stream", sa.Integer, nullable=False),
        sa.Column("task", sa.Text),
        sa.Column("prompt_family", sa.Text),
        sa.Column("sensitivity", sa.Text, nullable=False),
        sa.Column("policy_name", sa.Text),
        sa.Column("policy_version", sa.Text),
        sa.Column("router_version", sa.Text),
        sa.Column("catalog_version", sa.Text),
        sa.Column("config_hash", sa.Text, nullable=False),
        sa.Column("cache_result", sa.Text, nullable=False),
        sa.Column("final_model", sa.Text),
        sa.Column("status", sa.Text, nullable=False),
        sa.Column("error_code", sa.Text),
        sa.Column("http_status", sa.Integer, nullable=False),
        sa.Column("input_tokens", sa.Integer),
        sa.Column("cached_input_tokens", sa.Integer),
        sa.Column("cache_write_tokens", sa.Integer),
        sa.Column("output_tokens", sa.Integer),
        sa.Column("reasoning_tokens", sa.Integer),
        sa.Column("usage_estimated", sa.Integer, nullable=False, server_default="0"),
        sa.Column("ttft_ms", sa.Integer),
        sa.Column("total_ms", sa.Integer),
        sa.Column("overhead_us", sa.Integer),
        sa.Column("tags_json", sa.Text),
    )
    op.create_index("requests_app_time", "requests", ["app", "received_at"])
    op.create_index("requests_session_time", "requests", ["session_id", "received_at"])
    op.create_table(
        "attempts",
        sa.Column("request_id", sa.Text, sa.ForeignKey("requests.id"), primary_key=True),
        sa.Column("n", sa.Integer, primary_key=True),
        sa.Column("step", sa.Integer, nullable=False, server_default="0"),
        sa.Column("backend_id", sa.Text, nullable=False),
        sa.Column("model", sa.Text, nullable=False),
        sa.Column("started_at", sa.Text, nullable=False),
        sa.Column("ttft_ms", sa.Integer),
        sa.Column("total_ms", sa.Integer),
        sa.Column("status", sa.Text, nullable=False),
        sa.Column("error_class", sa.Text),
        sa.Column("input_tokens", sa.Integer),
        sa.Column("cached_input_tokens", sa.Integer),
        sa.Column("cache_write_tokens", sa.Integer),
        sa.Column("output_tokens", sa.Integer),
        sa.Column("reasoning_tokens", sa.Integer),
        sa.Column("provider_request_id", sa.Text),
    )
    op.create_table(
        "payloads",
        sa.Column("request_id", sa.Text, sa.ForeignKey("requests.id"), primary_key=True),
        sa.Column("created_at", sa.Text, nullable=False),
        sa.Column("request_zst", sa.LargeBinary),
        sa.Column("response_zst", sa.LargeBinary),
        sa.Column("redacted", sa.Integer, nullable=False, server_default="0"),
    )
    op.create_table(
        "api_keys",
        sa.Column("id", sa.Text, primary_key=True),
        sa.Column("name", sa.Text, nullable=False),
        sa.Column("key_hash", sa.Text, nullable=False),
        sa.Column("default_app", sa.Text, nullable=False),
        sa.Column("allowed_apps_json", sa.Text, nullable=False),
        sa.Column("allowed_models_json", sa.Text, nullable=False),
        sa.Column("budget_ids_json", sa.Text, nullable=False),
        sa.Column("scopes_json", sa.Text, nullable=False),
        sa.Column("created_at", sa.Text, nullable=False),
        sa.Column("revoked_at", sa.Text),
        sa.UniqueConstraint("key_hash", name="api_keys_hash_unique"),
    )


def downgrade() -> None:
    op.drop_table("api_keys")
    op.drop_table("payloads")
    op.drop_table("attempts")
    op.drop_index("requests_session_time", table_name="requests")
    op.drop_index("requests_app_time", table_name="requests")
    op.drop_table("requests")
