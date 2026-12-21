"""Refine public screening, source identities, area links and scene counts."""

from alembic import op

revision = "3a8e9d6f204b"
down_revision = "f71ac44ea21c"
branch_labels = None
depends_on = None

_SOURCE_SCORE_THRESHOLD = 0
_GEOMETRY_THRESHOLD = 0.8
# Match the expression indexed by bc45a70eb891.
_SCENE_GEOMETRY = """
    CASE WHEN ST_XMax(geometry::geometry) - ST_XMin(geometry::geometry) > 180
         THEN ST_WrapX(ST_ShiftLongitude(geometry::geometry), 180, -360)
         ELSE geometry::geometry END
"""
_DROP_VIEWS = """
    DROP VIEW api.area_associations, api.source_associations, api.curated_slicks,
              api.raw_detections, api.scene_inventory, api_private.candidates,
              api.source_type_catalog, api.area_type_catalog, api.area_catalog,
              api_private.area_matches;
    DROP INDEX public.idx_api_source_type;
"""
_AREA_ASSOCIATIONS = """
    CREATE VIEW api.area_associations AS
    SELECT m.slick_id || ':' || m.area_id AS id, m.*, s.slick_timestamp
    FROM (SELECT * FROM api_private.area_matches ORDER BY slick_id, area_id) m
    JOIN api.curated_slicks s ON s.id = m.slick_id;
"""


def upgrade() -> None:
    # Also cover upgrades resumed from an intermediate v2 revision.
    op.execute("SET LOCAL lock_timeout = '3s'")
    op.execute("DROP VIEW api.source_catalog")
    op.execute(_DROP_VIEWS)
    op.execute(f"""
        CREATE UNIQUE INDEX idx_api_source_type ON public.source_type (short_name)
        WHERE short_name IN ('VESSEL', 'INFRA', 'DARK', 'NATURAL');

        CREATE VIEW api.source_type_catalog AS
        SELECT t.short_name AS id, t.long_name AS name, ref.provider,
               ref.provider || '. ' || ref.dataset AS citation, ref.source_url,
               CASE WHEN t.short_name <> 'DARK' THEN t.ext_id_name END AS ext_id_name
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

        -- A DARK ext_id encodes estimated length. It cannot identify a vessel.
        CREATE VIEW api_private.candidates AS
        SELECT a.id, a.slick AS slick_id, t.short_name AS source_type,
               named.ext_id AS source_ext_id,
               a.rank AS source_rank, a.collated_score AS source_score,
               a.hitl_verification AS source_verified, a.hitl_time AS source_reviewed_at
        FROM public.slick_to_source a
        JOIN public.source s ON s.id = a.source
        JOIN public.source_type t ON t.id = s.type
        -- A CASE around ext_id forces a full source scan for MMSI and structure lookups.
        LEFT JOIN public.source named ON named.id = a.source AND t.short_name <> 'DARK'
        WHERE t.short_name IN ('VESSEL', 'INFRA', 'DARK', 'NATURAL')
          AND a.active AND a.hitl_verification IS NOT FALSE
          AND (a.collated_score > {_SOURCE_SCORE_THRESHOLD} OR a.hitl_verification IS TRUE);

        -- Scene counts and individual items use the same screen. Only a human
        -- classification or a deterministic mask can veto on class.
        CREATE VIEW api_private.screened_detections AS
        SELECT s.id, s.orchestrator_run, s.active, s.slick_timestamp, s.geometry,
               s.create_time AS created_at, s.area AS area_m2, s.length AS length_m,
               s.perimeter AS perimeter_m, s.polsby_popper, s.fill_factor,
               s.aspect_ratio_factor, s.geometric_slick_potential,
               c.short_name AS classification, c.long_name AS classification_name,
               review.update_time AS reviewed_at, score.max_source_score, v.updated_at,
               CASE
                 WHEN NOT s.active THEN 'inactive'
                 WHEN review.cls IN (
                     WITH RECURSIVE excluded AS (
                         SELECT id FROM public.cls WHERE short_name = 'NOT_OIL'
                         UNION
                         SELECT x.id FROM public.cls x JOIN excluded e ON x.supercls = e.id
                     )
                     SELECT id FROM excluded
                 ) THEN 'reviewed_not_oil'
                 WHEN review.cls IS NULL AND automatic.short_name = 'LAND' THEN 'land_mask'
                 WHEN review.cls IS NULL AND automatic.short_name = 'SEA_ICE' THEN 'sea_ice_mask'
                 WHEN score.max_source_score <= {_SOURCE_SCORE_THRESHOLD} THEN 'low_source_score'
                 WHEN score.max_source_score IS NULL AND s.geometric_slick_potential IS NULL
                     THEN 'missing_geometric_slick_potential'
                 WHEN score.max_source_score IS NULL AND s.geometric_slick_potential <= {_GEOMETRY_THRESHOLD}
                     THEN 'low_geometric_slick_potential'
               END AS curation_exclusion_reason
        FROM public.slick s
        LEFT JOIN public.cls automatic ON automatic.id = s.cls
        LEFT JOIN LATERAL (
            SELECT h.cls, h.update_time FROM public.hitl_slick h WHERE h.slick = s.id
            ORDER BY h.update_time DESC, h.id DESC LIMIT 1
        ) review ON true
        LEFT JOIN public.cls c ON c.id = review.cls
        LEFT JOIN LATERAL (
            SELECT a.collated_score AS max_source_score FROM public.slick_to_source a
            WHERE a.slick = s.id AND a.active AND a.hitl_verification IS NOT FALSE
              AND a.collated_score IS NOT NULL
            ORDER BY a.collated_score DESC LIMIT 1
        ) score ON true
        LEFT JOIN api_private.detection_version v ON v.slick_id = s.id;

        CREATE VIEW api.raw_detections AS
        SELECT s.id, s.slick_timestamp, s.geometry::geometry AS geometry,
               s.created_at, scene.scene_id, r.git_tag AS processing_git_tag, r.sea_ice_date,
               s.area_m2, s.length_m, s.perimeter_m, s.polsby_popper, s.fill_factor,
               s.aspect_ratio_factor, s.geometric_slick_potential,
               s.classification, s.classification_name, s.reviewed_at, s.max_source_score,
               'https://cerulean.skytruth.org/slicks/' || s.id AS slick_url,
               s.active, s.curation_exclusion_reason,
               s.curation_exclusion_reason IS NULL AS is_curated,
               matches.source_count, matches.verified_source_count, matches.source_ids, s.updated_at
        FROM api_private.screened_detections s
        LEFT JOIN public.orchestrator_run r ON r.id = s.orchestrator_run
        LEFT JOIN public.sentinel1_grd scene ON scene.id = r.sentinel1_grd
        LEFT JOIN LATERAL (
            SELECT COALESCE(sum(n), 0)::bigint AS source_count,
                   COALESCE(sum(verified), 0)::bigint AS verified_source_count,
                   COALESCE(jsonb_object_agg(source_type, ids) FILTER (WHERE ids IS NOT NULL), '{{}}') AS source_ids
            FROM (
                SELECT source_type, count(*) AS n, count(*) FILTER (WHERE source_verified) AS verified,
                       jsonb_agg(source_ext_id ORDER BY source_ext_id) FILTER (WHERE source_ext_id IS NOT NULL) AS ids
                FROM api_private.candidates WHERE slick_id = s.id GROUP BY source_type
            ) grouped
        ) matches ON s.curation_exclusion_reason IS NULL;

        CREATE VIEW api.area_type_catalog AS
        SELECT p.area_type AS id, t.long_name AS name, t.citation, t.source_url, p.area_version,
               CASE WHEN p.area_type = 'MPA' THEN ARRAY['WDPAID'] ELSE ARRAY['MRGID'] END AS identifier_names,
               'intersection'::text AS match_method, 0::float8 AS buffer_m
        FROM api_private.area_publication p JOIN public.aoi_type t ON t.short_name = p.area_type;

        -- The map currently needs explicit defaults when an AOI is provided.
        CREATE VIEW api.area_catalog AS
        SELECT id, name, area_type, identifiers, area_version,
               'https://cerulean.skytruth.org/?aoi=' || legacy_id ||
               '&area=0_Infinity&classes=2_3_4_5_6_7_8&date_range=' ||
               to_char((now() AT TIME ZONE 'UTC') - interval '1 year', 'YYYY-MM-DD') ||
               '_' || to_char(now() AT TIME ZONE 'UTC', 'YYYY-MM-DD') ||
               '&hitl_classes=2_3_4_5_6_7_8_9&hitl_review=0_1&min_confidence=0.7' ||
               '&slick_confidence=0.8&source_limit=3&source_score=0_Infinity&sources=1_2_3' AS area_url
        FROM api_private.areas;

        CREATE VIEW api_private.area_matches AS
        SELECT l.slick AS slick_id, a.id AS area_id, a.area_type, a.name AS area_name, a.area_version
        FROM public.slick_to_aoi l JOIN api_private.areas a ON a.legacy_id = l.aoi;

        CREATE VIEW api.curated_slicks AS
        SELECT id, slick_timestamp, geometry, created_at, scene_id, processing_git_tag,
               sea_ice_date, area_m2, length_m, perimeter_m, polsby_popper, fill_factor,
               aspect_ratio_factor, geometric_slick_potential, classification, classification_name,
               reviewed_at, max_source_score, source_count, verified_source_count, source_ids,
               slick_url, updated_at,
               COALESCE((
                   SELECT jsonb_object_agg(area_type, ids)
                   FROM (
                       SELECT area_type, jsonb_agg(area_id ORDER BY area_id) AS ids
                       FROM api_private.area_matches WHERE slick_id = s.id GROUP BY area_type
                   ) grouped
               ), '{{}}') AS area_ids
        FROM api.raw_detections s WHERE active AND is_curated;

        CREATE VIEW api.source_associations AS
        SELECT a.id, a.slick_id, s.slick_timestamp, a.source_type, a.source_ext_id,
               CASE WHEN a.source_ext_id ~ '^[A-Za-z0-9_-]+$' THEN
                 CASE a.source_type
                   WHEN 'VESSEL' THEN 'https://cerulean.skytruth.org/sources/vessel/' || a.source_ext_id
                   WHEN 'INFRA' THEN 'https://cerulean.skytruth.org/sources/infra/' || a.source_ext_id ||
                         '?structure_id=' || a.source_ext_id || '&source_score=0_Infinity&sources=2'
                 END
               END AS source_url,
               a.source_rank, a.source_score, a.source_verified, a.source_reviewed_at,
               s.scene_id, s.geometry, s.area_m2, s.geometric_slick_potential,
               s.classification AS slick_classification, s.classification_name AS slick_classification_name,
               s.slick_url, s.updated_at
        FROM api_private.candidates a
        JOIN api.curated_slicks s ON s.id = a.slick_id;

        CREATE VIEW api.scene_inventory AS
        SELECT g.id, g.scene_id, g.start_time AT TIME ZONE 'UTC' AS start_time,
               g.end_time AT TIME ZONE 'UTC' AS end_time, {_SCENE_GEOMETRY} AS geometry, g.mode,
               CASE WHEN r.success IS NOT NULL THEN r.inference_end_time AT TIME ZONE 'UTC' END AS processed_at,
               counts.raw_detection_count, counts.curated_slick_count,
               greatest(r.inference_start_time AT TIME ZONE 'UTC',
                        r.inference_end_time AT TIME ZONE 'UTC', counts.changed_at) AS updated_at
        FROM public.sentinel1_grd g
        LEFT JOIN LATERAL (
            SELECT id, success, inference_start_time, inference_end_time
            FROM public.orchestrator_run WHERE sentinel1_grd = g.id
            ORDER BY inference_start_time DESC, id DESC LIMIT 1
        ) r ON true
        LEFT JOIN LATERAL (
            SELECT count(*) AS raw_detection_count,
                   count(*) FILTER (WHERE curation_exclusion_reason IS NULL) AS curated_slick_count,
                   max(updated_at) AS changed_at
            FROM api_private.screened_detections WHERE orchestrator_run = r.id
        ) counts ON r.success;
    """)
    op.execute(_AREA_ASSOCIATIONS)


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '3s'")
    op.execute(_DROP_VIEWS)
    op.execute("DROP VIEW api_private.screened_detections")
    # Restore the contract used by the previous TiPG deployment.
    op.execute(f"""
        CREATE UNIQUE INDEX idx_api_source_type ON public.source_type (short_name)
        WHERE short_name IN ('VESSEL', 'INFRA', 'NATURAL');

        CREATE VIEW api.source_type_catalog AS
        SELECT short_name AS id, long_name AS name, citation, ext_id_name
        FROM public.source_type
        WHERE short_name IN ('VESSEL', 'INFRA', 'NATURAL');

        -- Share one visibility rule between the summary and the individual matches.
        -- DARK identifiers encode length and cannot identify an individual source.
        CREATE VIEW api_private.candidates AS
        SELECT a.id, a.slick AS slick_id, t.short_name AS source_type, s.ext_id AS source_ext_id,
               a.rank AS source_rank, a.collated_score AS source_score,
               a.hitl_verification AS source_verified, a.hitl_time AS source_reviewed_at,
               a.hitl_confidence AS source_review_confidence,
               a.create_time AS association_created_at,
               a.git_hash AS source_git_hash, a.git_tag AS source_git_tag
        FROM public.slick_to_source a
        JOIN public.source s ON s.id = a.source
        JOIN public.source_type t ON t.id = s.type
        WHERE t.short_name IN ('VESSEL', 'INFRA', 'NATURAL')
          AND a.active AND a.hitl_verification IS NOT FALSE
          AND (a.collated_score > 0 OR a.hitl_verification IS TRUE);

        -- Keep the screening rules in one view. Human review overrides the automatic class.
        CREATE VIEW api.raw_detections AS
        SELECT s.id, s.slick_timestamp, s.geometry::geometry AS geometry,
               s.create_time AS created_at, scene.scene_id, r.git_tag AS processing_git_tag,
               r.sea_ice_date, NULLIF(r.asa_vessel_time, TIMESTAMP 'epoch') AS vessel_analyzed_at,
               NULLIF(r.asa_infra_time, TIMESTAMP 'epoch') AS infrastructure_analyzed_at,
               s.area AS area_m2, s.length AS length_m, s.perimeter AS perimeter_m,
               s.polsby_popper, s.fill_factor, s.aspect_ratio_factor,
               s.geometric_slick_potential AS slick_confidence,
               c.short_name AS classification, c.long_name AS classification_name,
               review.update_time AS reviewed_at, review.confidence AS review_confidence,
               review.is_duplicate AS is_event_fragment, score.max_source_score,
               'https://cerulean.skytruth.org/slicks/' || s.id || '?slick_id=' || s.id
                 || '&utm_source=cerulean_api&utm_medium=referral&utm_campaign=slick_details'
                 AS slick_url,
               s.active, automatic.short_name AS automatic_classification,
               s.orchestrator_run AS run_id, s.precursor_slicks AS precursor_ids,
               screen.exclusion_reason, screen.exclusion_reason IS NULL AS is_curated,
               matches.source_count, matches.verified_source_count, matches.source_ids,
               v.updated_at, COALESCE(v.revision, 0) AS revision
        FROM public.slick s
        LEFT JOIN public.orchestrator_run r ON r.id = s.orchestrator_run
        LEFT JOIN public.sentinel1_grd scene ON scene.id = r.sentinel1_grd
        LEFT JOIN public.cls automatic ON automatic.id = s.cls
        LEFT JOIN LATERAL (
            SELECT h.cls, h.update_time, h.confidence, h.is_duplicate
            FROM public.hitl_slick h WHERE h.slick = s.id
            ORDER BY h.update_time DESC, h.id DESC LIMIT 1
        ) review ON true
        LEFT JOIN public.cls c ON c.id = review.cls
        -- Hidden types still count for screening. Zero is different from no score.
        LEFT JOIN LATERAL (
            SELECT a.collated_score AS max_source_score
            FROM public.slick_to_source a
            WHERE a.slick = s.id AND a.active AND a.hitl_verification IS NOT FALSE
              AND a.collated_score IS NOT NULL
            ORDER BY a.collated_score DESC LIMIT 1
        ) score ON true
        CROSS JOIN LATERAL (
            SELECT CASE
                     WHEN NOT s.active THEN 'inactive'
                     WHEN COALESCE(review.cls, s.cls) IN (
                         WITH RECURSIVE excluded AS (
                             SELECT id FROM public.cls WHERE short_name = 'NOT_OIL'
                             UNION
                             SELECT x.id FROM public.cls x JOIN excluded e ON x.supercls = e.id
                         )
                         SELECT id FROM excluded
                     ) THEN 'not_oil'
                     WHEN score.max_source_score <= 0 THEN 'nonpositive_score'
                     WHEN score.max_source_score IS NULL AND
                          (s.geometric_slick_potential > 0.8) IS NOT TRUE THEN 'low_or_missing_confidence'
                   END AS exclusion_reason
        ) screen
        LEFT JOIN LATERAL (
            SELECT COALESCE(sum(n), 0)::bigint AS source_count,
                   COALESCE(sum(verified), 0)::bigint AS verified_source_count,
                   COALESCE(jsonb_object_agg(source_type, ids), '{{}}') AS source_ids
            FROM (
                SELECT source_type, count(*) AS n, count(*) FILTER (WHERE source_verified) AS verified,
                       jsonb_agg(source_ext_id ORDER BY source_ext_id) AS ids
                FROM api_private.candidates WHERE slick_id = s.id GROUP BY source_type
            ) grouped
        ) matches ON screen.exclusion_reason IS NULL
        LEFT JOIN api_private.detection_version v ON v.slick_id = s.id;

        -- Keep active explicit so the partial time index remains usable.
        CREATE VIEW api.curated_slicks AS
        SELECT id, slick_timestamp, geometry, created_at, scene_id, processing_git_tag,
               sea_ice_date, vessel_analyzed_at, infrastructure_analyzed_at, area_m2,
               length_m, perimeter_m, polsby_popper, fill_factor, aspect_ratio_factor,
               slick_confidence, classification, classification_name, reviewed_at,
               review_confidence, is_event_fragment, max_source_score, source_count,
               verified_source_count, source_ids, slick_url, updated_at
        FROM api.raw_detections WHERE active AND is_curated;

        CREATE VIEW api.source_associations AS
        SELECT a.id, a.slick_id, s.slick_timestamp, a.source_type, a.source_ext_id,
               a.source_rank, a.source_score, a.source_verified, a.source_reviewed_at,
               a.source_review_confidence, a.association_created_at,
               a.source_git_hash, a.source_git_tag, s.scene_id, s.geometry, s.area_m2,
               s.slick_confidence, s.classification, s.classification_name,
               s.reviewed_at, s.is_event_fragment, s.slick_url, s.updated_at
        FROM api_private.candidates a
        JOIN api.curated_slicks s ON s.id = a.slick_id;

        -- Only infrastructure has a public location. Its external ID can use
        -- the existing lookup index directly, including on /items/{id}.
        CREATE VIEW api.source_catalog AS
        SELECT s.ext_id AS id, t.short_name AS source_type,
               s.ext_id AS source_ext_id, i.geometry::geometry AS geometry
        FROM public.source s
        JOIN public.source_type t ON t.id = s.type
        JOIN public.source_infra i ON i.source_id = s.id
        WHERE t.short_name = 'INFRA' AND EXISTS (
            SELECT 1 FROM api.source_associations a
            WHERE a.source_type = 'INFRA' AND a.source_ext_id = s.ext_id
        );

        CREATE VIEW api.scene_inventory AS
        SELECT g.id, g.scene_id, g.start_time AT TIME ZONE 'UTC' AS start_time,
               g.end_time AT TIME ZONE 'UTC' AS end_time, {_SCENE_GEOMETRY} AS geometry,
               g.absolute_orbit_number, g.mode, g.polarization, r.id AS run_id,
               r.git_tag AS processing_git_tag,
               CASE WHEN r.id IS NULL THEN 'no_run'
                    WHEN r.success THEN 'succeeded'
                    WHEN NOT r.success THEN 'failed'
                    ELSE 'unknown' END AS processing_status,
               CASE WHEN r.success IS NOT NULL THEN r.inference_end_time END AS processed_at,
               CASE WHEN r.success THEN
                   (SELECT count(*) FROM public.slick s WHERE s.orchestrator_run = r.id)
               END AS detection_count,
               r.asa_vessel_time AS vessel_analyzed_at,
               r.asa_infra_time AS infrastructure_analyzed_at,
               CASE WHEN r.asa_vessel_time IS NOT NULL AND r.asa_infra_time IS NOT NULL THEN 'complete'
                    WHEN r.asa_vessel_time IS NOT NULL OR r.asa_infra_time IS NOT NULL THEN 'partial'
                    ELSE 'unrecorded' END AS analysis_status
        FROM public.sentinel1_grd g
        LEFT JOIN LATERAL (
            -- The historical backfill used the epoch for assumed completion
            -- without a known time. Only count actual timestamps here.
            SELECT id, git_tag, success, inference_end_time,
                   NULLIF(asa_vessel_time, TIMESTAMP 'epoch') AS asa_vessel_time,
                   NULLIF(asa_infra_time, TIMESTAMP 'epoch') AS asa_infra_time
            FROM public.orchestrator_run WHERE sentinel1_grd = g.id
            ORDER BY inference_start_time DESC, id DESC LIMIT 1
        ) r ON true;

        CREATE VIEW api.area_type_catalog AS
        SELECT p.area_type AS id, t.long_name AS name, t.citation, t.source_url, p.area_version
        FROM api_private.area_publication p JOIN public.aoi_type t ON t.short_name = p.area_type;

        CREATE VIEW api.area_catalog AS
        SELECT id, name, area_type, identifiers, area_version FROM api_private.areas;

        CREATE VIEW api_private.area_matches AS
        SELECT l.slick AS slick_id, a.id AS area_id, a.area_type, a.name AS area_name,
               a.area_version, 'intersection'::text AS match_type, 0::float8 AS distance_m
        FROM public.slick_to_aoi l JOIN api_private.areas a ON a.legacy_id = l.aoi;
    """)
    op.execute(_AREA_ASSOCIATIONS)
