"""Add tags for registered scorers.

Create Date: 2026-12-20 00:00:00.000000

"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import mssql, mysql

# revision identifiers, used by Alembic.
revision = "a8f7c2d654e9"
down_revision = "e7f8a9b0c1d2"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "scorer_tags",
        sa.Column("scorer_id", sa.String(length=36), nullable=False),
        sa.Column(
            "key",
            sa
            .String(250)
            .with_variant(mysql.VARCHAR(250, collation="utf8mb4_bin"), "mysql")
            .with_variant(mssql.VARCHAR(250, collation="SQL_Latin1_General_CP1_CS_AS"), "mssql"),
            nullable=False,
        ),
        sa.Column("value", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["scorer_id"],
            ["scorers.scorer_id"],
            name="fk_scorer_tags_scorer_id",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("scorer_id", "key", name="scorer_tag_pk"),
    )


def downgrade():
    op.drop_table("scorer_tags")
