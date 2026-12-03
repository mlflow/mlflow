"""Track registry-owned Agent Plugin package trees independently of their versions."""

import sqlalchemy as sa
from alembic import op

revision = "17cd82e590a4"
down_revision = "6df7b2ec2a51"
branch_labels = None
depends_on = None


def upgrade():
    # Existing source URIs alone cannot establish who uploaded the content.
    op.create_table(
        "agent_plugin_uploads",
        sa.Column("workspace", sa.String(63), nullable=False),
        sa.Column("path", sa.String(256), nullable=False),
        sa.Column("retired", sa.Boolean(), nullable=False),
        sa.PrimaryKeyConstraint("workspace", "path", name="agent_plugin_uploads_pk"),
    )


def downgrade():
    op.drop_table("agent_plugin_uploads")
