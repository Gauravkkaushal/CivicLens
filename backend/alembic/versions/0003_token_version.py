"""users.token_version: lets a password change or "sign out everywhere" revoke issued sessions

Revision ID: 0003_token_version
Revises: 0002_field_research
Create Date: 2026-12-03
"""
import sqlalchemy as sa
from alembic import op

revision = "0003_token_version"
down_revision = "0002_field_research"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("users", sa.Column("token_version", sa.Integer(), nullable=False, server_default="0"))


def downgrade():
    op.drop_column("users", "token_version")
