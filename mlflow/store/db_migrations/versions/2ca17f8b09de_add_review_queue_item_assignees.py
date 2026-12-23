"""add review queue item assignees

Revision ID: 2ca17f8b09de
Revises: a8f7c2d654e9

"""

import sqlalchemy as sa
from alembic import op

revision = "2ca17f8b09de"
down_revision = "a8f7c2d654e9"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "review_queue_item_assignees",
        sa.Column("queue_id", sa.String(length=36), nullable=False),
        sa.Column("item_id", sa.String(length=50), nullable=False),
        sa.Column("user_id", sa.String(length=250), nullable=False),
        sa.PrimaryKeyConstraint(
            "queue_id", "item_id", "user_id", name="review_queue_item_assignees_pk"
        ),
        sa.ForeignKeyConstraint(
            ["queue_id", "item_id"],
            ["review_queue_items.queue_id", "review_queue_items.item_id"],
            name="fk_review_queue_item_assignees_item",
            ondelete="CASCADE",
        ),
    )
    op.create_index(
        "index_review_queue_item_assignees_queue_user",
        "review_queue_item_assignees",
        ["queue_id", "user_id"],
    )


def downgrade():
    op.drop_table("review_queue_item_assignees")
