"""add pending_span_events table

Create Date: 2026-12-19 18:00:00.000000

"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.mysql import LONGTEXT

from mlflow.store.tracking.dbmodels.models import SqlPendingSpanEvent

# revision identifiers, used by Alembic.
revision = "3a7c5e9b1d42"
down_revision = "e7f8a9b0c1d2"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        SqlPendingSpanEvent.__tablename__,
        sa.Column("id", sa.Integer(), nullable=False, autoincrement=True),
        sa.Column("experiment_id", sa.Integer(), nullable=False),
        sa.Column("trace_id", sa.String(length=50), nullable=False),
        sa.Column("span_id", sa.String(length=50), nullable=True),
        sa.Column("event", sa.Text().with_variant(LONGTEXT, "mysql"), nullable=False),
        sa.Column("created_timestamp_ms", sa.BigInteger(), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pending_span_events_pk"),
    )
    with op.batch_alter_table(SqlPendingSpanEvent.__tablename__, schema=None) as batch_op:
        batch_op.create_index("index_pending_span_events_trace_id", ["trace_id"], unique=False)
        batch_op.create_index(
            "index_pending_span_events_created_timestamp_ms",
            ["created_timestamp_ms"],
            unique=False,
        )


def downgrade():
    op.drop_table(SqlPendingSpanEvent.__tablename__)
