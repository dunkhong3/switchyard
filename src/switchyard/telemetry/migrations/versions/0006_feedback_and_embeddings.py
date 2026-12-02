"""The feedback and request_embeddings tables of M15 (design sections 5.8 and 14.8).

Feedback is keyed by request and source, so sending the same feedback again
replaces it, and it names no foreign key, because feedback may arrive before
the ledger writer has stored its request. A routing embedding is stored as
float16, which is 768 bytes for the 384 dimensions of the default embedder.

Revision ID: 0006
Revises: 0005
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "feedback",
        sa.Column("request_id", sa.Text, primary_key=True),
        sa.Column("source", sa.Text, primary_key=True),
        sa.Column("label", sa.Text, nullable=False),
        sa.Column("score", sa.Float),
        sa.Column("reason", sa.Text),
        sa.Column("comment", sa.Text),
        sa.Column("key_id", sa.Text),
        sa.Column("created_at", sa.Text, nullable=False),
    )
    op.create_table(
        "request_embeddings",
        sa.Column("request_id", sa.Text, primary_key=True),
        sa.Column("model", sa.Text, nullable=False),
        sa.Column("dim", sa.Integer, nullable=False),
        sa.Column("vector", sa.LargeBinary, nullable=False),
        sa.Column("created_at", sa.Text, nullable=False),
    )
    op.create_index("ix_request_embeddings_created_at", "request_embeddings", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_request_embeddings_created_at", table_name="request_embeddings")
    op.drop_table("request_embeddings")
    op.drop_table("feedback")
