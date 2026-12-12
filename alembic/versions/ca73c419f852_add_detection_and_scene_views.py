"""Expose retained detection IDs and recorded scene processing in v2."""

from alembic import op

revision = "ca73c419f852"
down_revision = "ae31b7c92f04"
branch_labels = None
depends_on = None

# A Sentinel-1 scene is local. Split a wrapped ring at the date line before
# planar bbox tests and GeoJSON serialization. Index the same expression.
_SCENE_GEOMETRY = """
    CASE WHEN ST_XMax(geometry::geometry) - ST_XMin(geometry::geometry) > 180
         THEN ST_WrapX(ST_ShiftLongitude(geometry::geometry), 180, -360)
         ELSE geometry::geometry END
"""

# Keep the existing curated schema, column order, grants and dependent views.
_CURATED_FIELDS = """
    id, slick_timestamp, geometry, created_at, scene_id, processing_git_tag,
    sea_ice_date, vessel_analyzed_at, infrastructure_analyzed_at, area_m2,
    length_m, perimeter_m, polsby_popper, fill_factor, aspect_ratio_factor,
    slick_confidence, classification, classification_name, reviewed_at,
    review_confidence, is_event_fragment, max_source_score, source_count,
    verified_source_count, source_ids, slick_url
"""

# Inlineable so ID, time and spatial predicates reach the base tables. The
# automatic class includes land/ice overrides. Human review takes precedence.
_DETECTIONS = """
    SELECT d.*, d.exclusion_reason IS NULL AS is_curated,
           matches.source_count, matches.verified_source_count, matches.source_ids
    FROM (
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
               CASE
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
    ) d
    LEFT JOIN LATERAL (
        SELECT COALESCE(sum(n), 0)::bigint AS source_count,
               COALESCE(sum(verified), 0)::bigint AS verified_source_count,
               COALESCE(jsonb_object_agg(source_type, ids), '{}') AS source_ids
        FROM (
            SELECT source_type, count(*) AS n, count(*) FILTER (WHERE source_verified) AS verified,
                   jsonb_agg(source_ext_id ORDER BY source_ext_id) AS ids
            FROM api_private.candidates WHERE slick_id = d.id GROUP BY source_type
        ) grouped
    ) matches ON d.exclusion_reason IS NULL
"""


def upgrade() -> None:
    with op.get_context().autocommit_block():
        for index in (
            "idx_api_raw_time ON public.slick (slick_timestamp, id)",
            "idx_api_scene_time ON public.sentinel1_grd ((start_time AT TIME ZONE 'UTC'), id)",
            f"idx_api_scene_geom ON public.sentinel1_grd USING gist (({_SCENE_GEOMETRY}))",
        ):
            op.execute(f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {index}")

    # One stamp per touched detection. No historical backfill or event log.
    # Keep the clock off the wide PostGIS rows and out of the legacy API.
    op.execute("""
        CREATE TABLE api_private.detection_version (
            slick_id bigint PRIMARY KEY REFERENCES public.slick(id) ON DELETE CASCADE,
            updated_at timestamptz NOT NULL,
            revision bigint NOT NULL
        );

        CREATE FUNCTION api_private.touch_detection() RETURNS trigger
        LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
        DECLARE ids bigint[];
        BEGIN
            IF TG_TABLE_NAME = 'slick' THEN
                ids := ARRAY[NEW.id];
            ELSIF TG_TABLE_NAME = 'orchestrator_run' THEN
                ids := ARRAY(SELECT id FROM public.slick WHERE orchestrator_run = NEW.id);
            ELSIF TG_TABLE_NAME = 'source' THEN
                ids := ARRAY(SELECT slick FROM public.slick_to_source WHERE source = NEW.id);
            ELSIF TG_TABLE_NAME = 'sentinel1_grd' THEN
                ids := ARRAY(SELECT s.id FROM public.slick s JOIN public.orchestrator_run r
                             ON r.id = s.orchestrator_run WHERE r.sentinel1_grd = NEW.id);
            ELSE
                ids := ARRAY[OLD.slick, NEW.slick];
            END IF;
            INSERT INTO api_private.detection_version AS v (slick_id, updated_at, revision)
            SELECT id, clock_timestamp(), 1
            FROM (SELECT DISTINCT id FROM unnest(ids) id WHERE id IS NOT NULL ORDER BY id) changed
            ON CONFLICT (slick_id) DO UPDATE SET
                updated_at = clock_timestamp(), revision = v.revision + 1;
            RETURN NULL;
        END $$;
        REVOKE ALL ON FUNCTION api_private.touch_detection() FROM PUBLIC;

        CREATE TRIGGER api_detection_version AFTER INSERT OR UPDATE OF
            slick_timestamp, geometry, active, orchestrator_run, create_time, cls,
            precursor_slicks, area, length, perimeter, polsby_popper, fill_factor,
            aspect_ratio_factor, geometric_slick_potential ON public.slick
            FOR EACH ROW EXECUTE FUNCTION api_private.touch_detection();
        CREATE TRIGGER api_detection_version AFTER INSERT OR UPDATE OR DELETE ON public.hitl_slick
            FOR EACH ROW EXECUTE FUNCTION api_private.touch_detection();
        CREATE TRIGGER api_detection_version AFTER INSERT OR DELETE OR UPDATE OF
            slick, source, active, collated_score, hitl_verification ON public.slick_to_source
            FOR EACH ROW EXECUTE FUNCTION api_private.touch_detection();
        CREATE TRIGGER api_detection_version AFTER UPDATE OF git_tag, sentinel1_grd,
            sea_ice_date, asa_vessel_time, asa_infra_time ON public.orchestrator_run
            FOR EACH ROW EXECUTE FUNCTION api_private.touch_detection();
        CREATE TRIGGER api_detection_version AFTER UPDATE OF scene_id ON public.sentinel1_grd
            FOR EACH ROW EXECUTE FUNCTION api_private.touch_detection();
        CREATE TRIGGER api_detection_version AFTER UPDATE OF type, ext_id ON public.source
            FOR EACH ROW EXECUTE FUNCTION api_private.touch_detection();
    """)

    op.execute(f"""
        CREATE VIEW api.raw_detections AS
        SELECT d.*, v.updated_at, COALESCE(v.revision, 0) AS revision
        FROM ({_DETECTIONS}) d
        LEFT JOIN api_private.detection_version v ON v.slick_id = d.id;

        -- Keep active explicit so the partial time index remains usable.
        CREATE OR REPLACE VIEW api.curated_slicks AS
        SELECT {_CURATED_FIELDS} FROM api.raw_detections WHERE active AND is_curated;
    """)

    op.execute(f"""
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

        GRANT SELECT ON api.raw_detections, api.scene_inventory TO cerulean_api_reader;
        COMMENT ON VIEW api.raw_detections IS
            'All retained detection records, including inactive rows and false positives. Use curated_slicks for investigations.';
        COMMENT ON COLUMN api.raw_detections.exclusion_reason IS
            'First failing condition: inactive, not_oil, nonpositive_score or low_or_missing_confidence. Null for curated rows.';
        COMMENT ON COLUMN api.raw_detections.precursor_ids IS 'Recorded prior detection IDs only. Null means unknown.';
        COMMENT ON COLUMN api.raw_detections.updated_at IS 'Latest tracked detection, review, match or processing write. Null before tracking.';
        COMMENT ON COLUMN api.raw_detections.revision IS 'Per-detection write counter since tracking began. Zero for untouched older records.';
        COMMENT ON VIEW api.scene_inventory IS 'Recorded Sentinel-1 scenes and the latest processing attempt for each. Includes scenes without detections.';
        COMMENT ON COLUMN api.scene_inventory.start_time IS 'Acquisition start in UTC. Used by datetime.';
        COMMENT ON COLUMN api.scene_inventory.detection_count IS 'Retained raw detections for the latest attempt. Null unless that attempt succeeded.';
        COMMENT ON COLUMN api.scene_inventory.analysis_status IS 'Recorded completion of vessel and infrastructure analyses, independent of processing status.';
    """)


def downgrade() -> None:
    op.execute(f"""
        CREATE OR REPLACE VIEW api.curated_slicks AS
        SELECT {_CURATED_FIELDS} FROM ({_DETECTIONS}) d WHERE active AND is_curated;
        DROP VIEW api.scene_inventory, api.raw_detections;
        DROP TRIGGER api_detection_version ON public.slick;
        DROP TRIGGER api_detection_version ON public.hitl_slick;
        DROP TRIGGER api_detection_version ON public.slick_to_source;
        DROP TRIGGER api_detection_version ON public.orchestrator_run;
        DROP TRIGGER api_detection_version ON public.sentinel1_grd;
        DROP TRIGGER api_detection_version ON public.source;
        DROP FUNCTION api_private.touch_detection();
        DROP TABLE api_private.detection_version;
        DROP INDEX public.idx_api_scene_geom, public.idx_api_scene_time, public.idx_api_raw_time;
    """)
