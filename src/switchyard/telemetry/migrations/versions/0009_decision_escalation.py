"""How a session in trouble moved to the strong model, in each decision (design section 7.11).

An agent session that shows trouble moves to the strong model and holds it,
and the decisions table now says so in a column of its own, so the ledger
can be asked which requests moved a session and which kept it there, beside
the full account in the decision's trace.

Revision ID: 0009
Revises: 0008
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("decisions", sa.Column("escalation", sa.Text))


def downgrade() -> None:
    with op.batch_alter_table("decisions") as batch:
        batch.drop_column("escalation")
