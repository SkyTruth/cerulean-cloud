"""Seed historical update times and align source summaries with public matches."""

from alembic import op

revision = "b70f3c2d94e1"
down_revision = "3a8e9d6f204b"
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
                INSERT INTO api_private.detection_version (slick_id, updated_at, revision)
                SELECT s.id, greatest(
                    s.create_time,
                    (SELECT max(h.update_time) FROM public.hitl_slick h WHERE h.slick = s.id),
                    (SELECT max(greatest(a.create_time, a.hitl_time))
                     FROM public.slick_to_source a WHERE a.slick = s.id)
                ) AT TIME ZONE 'UTC', 0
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


def _source_views(*, legacy):
    # Preserve the previous query plan and null semantics on downgrade.
    id_name = "t.ext_id_name"
    source_id = "s.ext_id"
    extra_join = ""
    verified = (
        "CASE WHEN s.reviewed_at IS NOT NULL THEN matches.verified_source_count END"
    )
    id_filter = group_filter = ""
    if legacy:
        id_name = "CASE WHEN t.short_name <> 'DARK' THEN t.ext_id_name END"
        source_id = "named.ext_id"
        extra_join = "LEFT JOIN public.source named ON named.id = a.source AND t.short_name <> 'DARK'"
        verified = "matches.verified_source_count"
        id_filter = "FILTER (WHERE source_ext_id IS NOT NULL)"
        group_filter = "FILTER (WHERE ids IS NOT NULL)"

    op.execute(f"""
        CREATE OR REPLACE VIEW api.source_type_catalog AS
        SELECT t.short_name AS id, t.long_name AS name, ref.provider,
               ref.provider || '. ' || ref.dataset AS citation, ref.source_url,
               {id_name} AS ext_id_name
        FROM public.source_type t JOIN (VALUES
            ('VESSEL', 'Global Fishing Watch',
             'Vessel positions from Automatic Identification System (AIS) messages, pipeline v5.',
             'https://globalfishingwatch.org/datasets-and-code/'),
            ('INFRA', 'Global Fishing Watch',
             'Fixed offshore infrastructure, filtered dataset (public-fixed-infrastructure-filtered).',
             'https://globalfishingwatch.org/platform-update/bulk-download-of-fixed-infrastructure-dataset/'),
            ('DARK', 'Global Fishing Watch',
             'Sentinel-1 radar vessel detections, SAR pipeline v1. No confident AIS match or vessel identifier.',
             'https://globalfishingwatch.org/platform-update/2024-may-data-download-portal-new-dataset-released-featuring-vessel-detections-from-sentinel-1-sar/'),
            ('NATURAL', 'SkyTruth',
             'Cerulean natural oil seep reference locations.',
             'https://skytruth.org/cerulean/')
        ) ref(code, provider, dataset, source_url) ON ref.code = t.short_name;

        CREATE OR REPLACE VIEW api_private.candidates AS
        SELECT a.id, a.slick AS slick_id, t.short_name AS source_type,
               {source_id} AS source_ext_id,
               a.rank AS source_rank, a.collated_score AS source_score,
               a.hitl_verification AS source_verified, a.hitl_time AS source_reviewed_at
        FROM public.slick_to_source a
        JOIN public.source s ON s.id = a.source
        JOIN public.source_type t ON t.id = s.type
        {extra_join}
        WHERE t.short_name IN ('VESSEL', 'INFRA', 'DARK', 'NATURAL')
          AND a.active AND a.hitl_verification IS NOT FALSE
          AND (a.collated_score > 0 OR a.hitl_verification IS TRUE);

        CREATE OR REPLACE VIEW api.raw_detections AS
        SELECT s.id, s.slick_timestamp, s.geometry::geometry AS geometry,
               s.created_at, scene.scene_id, r.git_tag AS processing_git_tag, r.sea_ice_date,
               s.area_m2, s.length_m, s.perimeter_m, s.polsby_popper, s.fill_factor,
               s.aspect_ratio_factor, s.geometric_slick_potential,
               s.classification, s.classification_name, s.reviewed_at, s.max_source_score,
               'https://cerulean.skytruth.org/slicks/' || s.id AS slick_url,
               s.active, s.curation_exclusion_reason,
               s.curation_exclusion_reason IS NULL AS is_curated,
               matches.source_count, {verified} AS verified_source_count,
               matches.source_ids, s.updated_at
        FROM api_private.screened_detections s
        LEFT JOIN public.orchestrator_run r ON r.id = s.orchestrator_run
        LEFT JOIN public.sentinel1_grd scene ON scene.id = r.sentinel1_grd
        LEFT JOIN LATERAL (
            SELECT COALESCE(sum(n), 0)::bigint AS source_count,
                   COALESCE(sum(verified), 0)::bigint AS verified_source_count,
                   COALESCE(jsonb_object_agg(source_type, ids) {group_filter}, '{{}}') AS source_ids
            FROM (
                SELECT source_type, count(*) AS n, count(*) FILTER (WHERE source_verified) AS verified,
                       jsonb_agg(source_ext_id ORDER BY source_ext_id) {id_filter} AS ids
                FROM api_private.candidates WHERE slick_id = s.id GROUP BY source_type
            ) grouped
        ) matches ON s.curation_exclusion_reason IS NULL;
    """)


def upgrade() -> None:
    # Commit trigger installation before seeding. Release locks after each batch.
    with op.get_context().autocommit_block():
        with op.get_bind().connection.cursor() as cursor:
            seed_detection_versions(cursor)
    _source_views(legacy=False)


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '3s'")
    _source_views(legacy=True)
    # The first live edit advances revision 0 to 1. Preserve every live write.
    op.execute("DELETE FROM api_private.detection_version WHERE revision = 0")
