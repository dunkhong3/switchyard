"""Cost columns on requests and attempts, in integer nanodollars (M4).

Revision ID: 0002
Revises: 0001
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for name in ("est_cost_nusd", "cost_nusd", "gpu_alloc_nusd", "cache_savings_nusd"):
        op.add_column("requests", sa.Column(name, sa.BigInteger))
    for name in ("est_cost_nusd", "cost_nusd", "cache_savings_nusd", "gpu_alloc_nusd"):
        op.add_column("attempts", sa.Column(name, sa.BigInteger))
    op.add_column("attempts", sa.Column("gpu_seconds", sa.Float))
    op.add_column("attempts", sa.Column("energy_j", sa.Float))


def downgrade() -> None:
    with op.batch_alter_table("attempts") as batch:
        for name in (
            "energy_j",
            "gpu_seconds",
            "gpu_alloc_nusd",
            "cache_savings_nusd",
            "cost_nusd",
            "est_cost_nusd",
        ):
            batch.drop_column(name)
    with op.batch_alter_table("requests") as batch:
        for name in ("cache_savings_nusd", "gpu_alloc_nusd", "cost_nusd", "est_cost_nusd"):
            batch.drop_column(name)
