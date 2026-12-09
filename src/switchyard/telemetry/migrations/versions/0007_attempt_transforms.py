"""The translation losses of each attempt, as a JSON list of names (design section 6.3).

An adapter names every loss its translation makes, such as `schema_closed`,
and each attempt that got an answer keeps those names in `transforms_json`,
which stays null when nothing was lost.

Revision ID: 0007
Revises: 0006
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("attempts", sa.Column("transforms_json", sa.Text))


def downgrade() -> None:
    with op.batch_alter_table("attempts") as batch:
        batch.drop_column("transforms_json")
