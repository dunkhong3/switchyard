"""What the gateway knows the roles of each app by (design section 7.2, ADR 0056).

A prompt that holds a customer's name or a date is another prompt with every
session, so the gateway recognizes its role by the text that stays the same,
which it keeps as hashes, and which has to outlive a restart. The sessions and
the labels of an older ledger stay as they are, because the role of a prompt
that never changes keeps the name that it always had.

Revision ID: 0010
Revises: 0009
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "prompt_roles",
        sa.Column("app", sa.Text, primary_key=True),
        sa.Column("role", sa.Text, primary_key=True),
        sa.Column("tools", sa.Text, nullable=False),
        sa.Column("runs", sa.LargeBinary, nullable=False),
        sa.Column("state_json", sa.Text, nullable=False),
        sa.Column("used", sa.Integer, nullable=False),
    )


def downgrade() -> None:
    op.drop_table("prompt_roles")
