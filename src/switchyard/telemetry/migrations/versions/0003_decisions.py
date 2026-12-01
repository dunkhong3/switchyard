"""The decisions table, which keeps every routing trace (M5).

Revision ID: 0003
Revises: 0002
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "decisions",
        sa.Column("request_id", sa.Text, sa.ForeignKey("requests.id"), primary_key=True),
        sa.Column("trace_json", sa.Text, nullable=False),
        sa.Column("chosen_model", sa.Text),
        sa.Column("plan_type", sa.Text),
        sa.Column("propensity", sa.Float, nullable=False, server_default="1.0"),
        sa.Column("explored", sa.Integer, nullable=False, server_default="0"),
        sa.Column("snapshot_hash", sa.Text, nullable=False),
    )


def downgrade() -> None:
    op.drop_table("decisions")
