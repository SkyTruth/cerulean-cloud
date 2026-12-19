"""Search public EEZs by each sovereign name without changing catalog rows."""

from alembic import op

revision = "e327b85fc4d6"
down_revision = "d924ccf6b031"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE VIEW api_private.area_search_terms AS
        SELECT a.id, unnest(e.sovereigns) AS name
        FROM api_private.areas a JOIN public.aoi_eez e ON e.aoi_id = a.legacy_id
        WHERE a.area_type = 'EEZ';
    """)


def downgrade() -> None:
    op.execute("DROP VIEW api_private.area_search_terms")
