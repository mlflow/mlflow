"""Add scheduler lease owner token.

Revision ID: 7b3fe9d2c1a8
Revises: e7f8a9b0c1d2
"""

import sqlalchemy as sa
from alembic import op

revision = "7b3fe9d2c1a8"
down_revision = "e7f8a9b0c1d2"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("scheduler_leases", sa.Column("owner_token", sa.String(36), nullable=True))


def downgrade():
    with op.batch_alter_table("scheduler_leases") as batch_op:
        batch_op.drop_column("owner_token")
