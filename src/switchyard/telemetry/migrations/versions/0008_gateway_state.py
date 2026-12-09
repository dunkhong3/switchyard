"""What the gateway keeps between restarts (design sections 9.3, 9.5, 9.6 and 13.6).

Sessions, compaction checkpoints, cached answers, logins to the admin pages
and a few small learned or daily values used to live only in memory, so a
restart lost them. These tables hold them, and the gateway writes them every
few seconds and when it stops, and reads them when it starts.

Revision ID: 0008
Revises: 0007
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "sessions",
        sa.Column("key", sa.Text, primary_key=True),
        sa.Column("app", sa.Text, nullable=False),
        sa.Column("created_at", sa.Text, nullable=False),
        sa.Column("last_seen_at", sa.Text, nullable=False),
        sa.Column("turns", sa.Integer, nullable=False),
        sa.Column("current_model", sa.Text),
        sa.Column("current_family", sa.Text),
        sa.Column("state_json", sa.Text, nullable=False),
    )
    op.create_index("ix_sessions_last_seen_at", "sessions", ["last_seen_at"])
    op.create_table(
        "compactions",
        sa.Column("session_key", sa.Text, primary_key=True),
        sa.Column("span_start", sa.Integer, primary_key=True),
        sa.Column("span_end", sa.Integer, nullable=False),
        sa.Column("span_hash", sa.Text, nullable=False),
        sa.Column("prompt_version", sa.Text, nullable=False),
        sa.Column("summary", sa.Text, nullable=False),
        sa.Column("created_at", sa.Text, nullable=False),
    )
    op.create_table(
        "cache_entries",
        sa.Column("key", sa.Text, primary_key=True),
        sa.Column("kind", sa.Text, nullable=False),
        sa.Column("scope", sa.Text),
        sa.Column("app", sa.Text, nullable=False),
        sa.Column("request_id", sa.Text),
        sa.Column("text", sa.Text),
        sa.Column("vector", sa.LargeBinary),
        sa.Column("response", sa.LargeBinary, nullable=False),
        sa.Column("size", sa.Integer, nullable=False),
        sa.Column("created_at", sa.Text, nullable=False),
    )
    op.create_index("ix_cache_entries_created_at", "cache_entries", ["created_at"])
    op.create_table(
        "ui_sessions",
        sa.Column("token_hash", sa.Text, primary_key=True),
        sa.Column("key_id", sa.Text, nullable=False),
        sa.Column("csrf", sa.Text, nullable=False),
        sa.Column("expires_at", sa.Text, nullable=False),
    )
    op.create_table(
        "gateway_state",
        sa.Column("name", sa.Text, primary_key=True),
        sa.Column("value_json", sa.Text, nullable=False),
        sa.Column("updated_at", sa.Text, nullable=False),
    )


def downgrade() -> None:
    op.drop_table("gateway_state")
    op.drop_table("ui_sessions")
    op.drop_index("ix_cache_entries_created_at", table_name="cache_entries")
    op.drop_table("cache_entries")
    op.drop_table("compactions")
    op.drop_index("ix_sessions_last_seen_at", table_name="sessions")
    op.drop_table("sessions")
