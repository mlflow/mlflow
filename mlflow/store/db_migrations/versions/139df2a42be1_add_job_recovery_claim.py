"""add job recovery claim and timeout

Revision ID: 139df2a42be1
Revises: 7b3fe9d2c1a8
"""

import sqlalchemy as sa
from alembic import op

revision = "139df2a42be1"
down_revision = "7b3fe9d2c1a8"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table("jobs") as batch_op:
        batch_op.add_column(sa.Column("claim_id", sa.String(36), nullable=True))
        batch_op.add_column(sa.Column("hard_timeout_at", sa.BigInteger(), nullable=True))


def downgrade():
    with op.batch_alter_table("jobs") as batch_op:
        batch_op.drop_column("hard_timeout_at")
        batch_op.drop_column("claim_id")
