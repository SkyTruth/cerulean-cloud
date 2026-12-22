"""Split stored slicks at the date line and seed detection update times."""

from alembic import op

revision = "a93d4b7e1f60"
down_revision = "5e1f7c90a2d4"
branch_labels = None
depends_on = None


def seed_detection_versions(cursor, batch_size=5000):
    """Reconstruct the last known event per detection, including inactive rows."""
    cursor.execute("SELECT min(id), max(id) FROM public.slick")
    first, last = cursor.fetchone()
    while first is not None and first <= last:
        # Scan a bounded ID page even on a retry with many existing versions.
        # A concurrent trigger always wins, regardless of which insert goes first.
        cursor.execute(
            """
            WITH batch AS MATERIALIZED (
                SELECT id, create_time FROM public.slick
                WHERE id BETWEEN %s AND %s ORDER BY id LIMIT %s
            ), seeded AS (
                INSERT INTO api_private.detection_version
                SELECT s.id, greatest(
                    s.create_time,
                    (SELECT max(h.update_time) FROM public.hitl_slick h WHERE h.slick = s.id),
                    (SELECT max(greatest(a.create_time, a.hitl_time))
                     FROM public.slick_to_source a WHERE a.slick = s.id)
                ) AT TIME ZONE 'UTC', api_private.best_score(s.id)
                FROM batch s
                WHERE NOT EXISTS (
                    SELECT 1 FROM api_private.detection_version v WHERE v.slick_id = s.id
                )
                ORDER BY s.id
                ON CONFLICT (slick_id) DO NOTHING
            )
            SELECT max(id) FROM batch
            """,
            (first, last, batch_size),
        )
        # All rows in this batch may already have a version.
        scanned = cursor.fetchone()[0]
        if scanned is None:
            break
        first = scanned + 1

    cursor.execute("ANALYZE api_private.detection_version")
    cursor.execute("""
        SELECT s.id FROM public.slick s
        WHERE NOT EXISTS (SELECT 1 FROM api_private.detection_version v WHERE v.slick_id = s.id)
        LIMIT 1
    """)
    if cursor.fetchone():
        raise RuntimeError("Incomplete detection update history")


def upgrade() -> None:
    # Commit trigger installation before seeding. Release locks after each batch.
    with op.get_context().autocommit_block():
        # The slick_split_at_date_line trigger splits the ring and matches areas again.
        op.execute("""
            UPDATE public.slick SET geometry = geometry
            WHERE ST_XMax(geometry::geometry) - ST_XMin(geometry::geometry) > 180
        """)
        with op.get_bind().connection.cursor() as cursor:
            seed_detection_versions(cursor)
        # The planner misjudges scene searches until the new index expressions on
        # sentinel1_grd have statistics. Autovacuum skips the other tables, which
        # are too small, and they start many joins.
        op.execute("""
            ANALYZE public.sentinel1_grd, public.cls, public.source_type, public.aoi_type,
                    public.aoi_user, api_private.area_publication, api_private.area_identity
        """)


def downgrade() -> None:
    """Keep the split geometry and the seeded times. Both are valid without v2."""
