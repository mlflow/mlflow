"""add rule-based routing config to endpoints and routing group to mappings

Revision ID: b3e8f1c2d4a6
Revises: 2ca17f8b09de

"""

import sqlalchemy as sa
from alembic import op

revision = "b3e8f1c2d4a6"
down_revision = "2ca17f8b09de"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table("endpoints", schema=None) as batch_op:
        batch_op.add_column(sa.Column("routing_config_json", sa.Text(), nullable=True))

    with op.batch_alter_table("endpoint_model_mappings", schema=None) as batch_op:
        batch_op.add_column(sa.Column("routing_group", sa.String(length=64), nullable=True))


def downgrade():
    with op.batch_alter_table("endpoint_model_mappings", schema=None) as batch_op:
        batch_op.drop_column("routing_group")

    with op.batch_alter_table("endpoints", schema=None) as batch_op:
        batch_op.drop_column("routing_config_json")
