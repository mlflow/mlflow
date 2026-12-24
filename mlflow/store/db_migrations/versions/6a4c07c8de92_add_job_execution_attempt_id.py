"""add job execution attempt identity

Revision ID: 6a4c07c8de92
Revises: 139df2a42be1
"""

import sqlalchemy as sa
from alembic import op

revision = "6a4c07c8de92"
down_revision = "139df2a42be1"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table("jobs") as batch_op:
        batch_op.add_column(sa.Column("execution_attempt_id", sa.String(36), nullable=True))


def downgrade():
    with op.batch_alter_table("jobs") as batch_op:
        batch_op.drop_column("execution_attempt_id")
