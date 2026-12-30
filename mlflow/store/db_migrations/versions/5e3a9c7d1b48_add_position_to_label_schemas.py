"""add position to label_schemas table

Create Date: 2026-12-27 00:00:00.000000

"""

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision = "5e3a9c7d1b48"
down_revision = "2ca17f8b09de"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table("label_schemas", schema=None) as batch_op:
        batch_op.add_column(sa.Column("position", sa.Integer(), nullable=True))


def downgrade():
    with op.batch_alter_table("label_schemas", schema=None) as batch_op:
        batch_op.drop_column("position")
