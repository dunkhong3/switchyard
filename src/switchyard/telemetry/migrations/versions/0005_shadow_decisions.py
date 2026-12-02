"""The shadow_decisions table, where shadow policy versions log what they would have chosen (M12).

The rest of governance lives in a database file of its own, which its store
creates (`switchyard.governance.store`), so this is the ledger's only new table.

Revision ID: 0005
Revises: 0004
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "shadow_decisions",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("request_id", sa.Text, nullable=False),
        sa.Column("policy", sa.Text, nullable=False),
        sa.Column("version", sa.Text, nullable=False),
        sa.Column("chosen_model", sa.Text),
        sa.Column("agrees", sa.Integer, nullable=False),
        sa.Column("est_cost_nusd", sa.BigInteger),
        sa.Column("at", sa.Text, nullable=False),
    )


def downgrade() -> None:
    op.drop_table("shadow_decisions")
