"""Add tags for registered scorers.

Create Date: 2026-12-20 00:00:00.000000

"""

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision = "a8f7c2d654e9"
down_revision = "e7f8a9b0c1d2"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "scorer_tags",
        sa.Column("scorer_id", sa.String(length=36), nullable=False),
        sa.Column("key", sa.String(length=250), nullable=False),
        sa.Column("value", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(["scorer_id"], ["scorers.scorer_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("scorer_id", "key", name="scorer_tag_pk"),
    )


def downgrade():
    op.drop_table("scorer_tags")
