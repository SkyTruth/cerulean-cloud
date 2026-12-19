"""Publish v2 detections, candidate sources and scene inventory with refresh tracking."""

from alembic import op

revision = "bc45a70eb891"
down_revision = "9c73b5c1d2e4"
branch_labels = None
depends_on = None

# A Sentinel-1 scene is local. Split a wrapped ring at the date line before
# planar bbox tests and GeoJSON serialization. Index the same expression.
_SCENE_GEOMETRY = """
    CASE WHEN ST_XMax(geometry::geometry) - ST_XMin(geometry::geometry) > 180
         THEN ST_WrapX(ST_ShiftLongitude(geometry::geometry), 180, -360)
         ELSE geometry::geometry END
"""


def upgrade() -> None:
    # Build on the live tables without blocking ingestion. The existing unique
    # (slick, source) constraint already covers lookups by slick alone.
    with op.get_context().autocommit_block():
        for index in (
            "idx_api_review ON public.hitl_slick (slick, update_time DESC, id DESC)",
            "idx_api_time ON public.slick (slick_timestamp, id) WHERE active",
            "idx_api_score ON public.slick_to_source (slick, collated_score DESC) "
            "WHERE active AND hitl_verification IS NOT FALSE AND collated_score IS NOT NULL",
            "idx_api_raw_time ON public.slick (slick_timestamp, id)",
            # PostgreSQL 18.6 and 18.7 deparse AT TIME ZONE with different parentheses in indexes.
            "idx_api_scene_time ON public.sentinel1_grd (timezone('UTC', start_time), id)",
            f"idx_api_scene_geom ON public.sentinel1_grd USING gist (({_SCENE_GEOMETRY}))",
        ):
            op.execute(f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {index}")

    op.execute("""
        CREATE SCHEMA api;
        CREATE SCHEMA api_private;

        -- Public type codes are item IDs. Together with the existing source
        -- (ext_id, type) key this also makes infrastructure IDs unambiguous.
        CREATE UNIQUE INDEX idx_api_source_type ON public.source_type (short_name)
        WHERE short_name IN ('VESSEL', 'INFRA', 'NATURAL');

        CREATE VIEW api.classification_catalog AS
        SELECT c.short_name AS id, c.long_name AS name, c.description,
               parent.short_name AS parent_id
        FROM public.cls c
        LEFT JOIN public.cls parent ON parent.id = c.supercls
        WHERE c.short_name IS NOT NULL;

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

        -- Only touched detections get a revision. No historical backfill.
        CREATE TABLE api_private.detection_version (
            slick_id bigint PRIMARY KEY REFERENCES public.slick(id) ON DELETE CASCADE,
            updated_at timestamptz NOT NULL,
            revision bigint NOT NULL
        );

        CREATE INDEX idx_api_detection_updated ON api_private.detection_version (updated_at, slick_id);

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
            slick, source, active, collated_score, hitl_verification, rank, hitl_time,
            hitl_confidence, create_time, git_hash, git_tag ON public.slick_to_source
            FOR EACH ROW EXECUTE FUNCTION api_private.touch_detection();
        CREATE TRIGGER api_detection_version AFTER UPDATE OF git_tag, sentinel1_grd,
            sea_ice_date, asa_vessel_time, asa_infra_time ON public.orchestrator_run
            FOR EACH ROW EXECUTE FUNCTION api_private.touch_detection();
        CREATE TRIGGER api_detection_version AFTER UPDATE OF scene_id ON public.sentinel1_grd
            FOR EACH ROW EXECUTE FUNCTION api_private.touch_detection();
        CREATE TRIGGER api_detection_version AFTER UPDATE OF type, ext_id ON public.source
            FOR EACH ROW EXECUTE FUNCTION api_private.touch_detection();

        -- Keep the screening rules in one view. Human review overrides the automatic class.
        CREATE VIEW api.raw_detections AS
        SELECT d.*, v.updated_at, COALESCE(v.revision, 0) AS revision
        FROM (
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
        ) d
        LEFT JOIN api_private.detection_version v ON v.slick_id = d.id;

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

        COMMENT ON COLUMN api.curated_slicks.updated_at IS
            'Latest tracked write to the detection, reviews, matches or processing. Null before tracking.';
        COMMENT ON COLUMN api.source_associations.updated_at IS
            'Shared with the parent detection and all its matches. Null before tracking.';

        COMMENT ON VIEW api.classification_catalog IS 'Human review classes and their parent classes.';
        COMMENT ON COLUMN api.classification_catalog.id IS 'Class code used by classification.';
        COMMENT ON COLUMN api.classification_catalog.name IS 'Class label.';
        COMMENT ON COLUMN api.classification_catalog.description IS 'Meaning of this class, if available.';
        COMMENT ON COLUMN api.classification_catalog.parent_id IS 'Parent class code, null at the root.';

        COMMENT ON VIEW api.source_type_catalog IS 'Source types available in public matches.';
        COMMENT ON COLUMN api.source_type_catalog.id IS 'Code used by source_type and source_ids.';
        COMMENT ON COLUMN api.source_type_catalog.name IS 'Source type label.';
        COMMENT ON COLUMN api.source_type_catalog.citation IS 'Provider or dataset credit.';
        COMMENT ON COLUMN api.source_type_catalog.ext_id_name IS 'Meaning of source_ext_id for this type.';

        COMMENT ON VIEW api.source_catalog IS 'Infrastructure with a public match to a curated slick.';
        COMMENT ON COLUMN api.source_catalog.id IS 'Infrastructure ID from source_ids.INFRA.';
        COMMENT ON COLUMN api.source_catalog.source_type IS 'INFRA for every catalog entry.';
        COMMENT ON COLUMN api.source_catalog.source_ext_id IS 'Structure ID as text.';
        COMMENT ON COLUMN api.source_catalog.geometry IS 'Infrastructure location in WGS84.';

        COMMENT ON VIEW api.curated_slicks IS
            'Active slicks outside the reviewed or automatic Not Oil subtree. Requires a positive source score or, only without a score, slick confidence above 0.8.';
        COMMENT ON COLUMN api.curated_slicks.id IS 'Slick ID. Reprocessing can replace this ID.';
        COMMENT ON COLUMN api.curated_slicks.created_at IS 'Slick record creation time in UTC.';
        COMMENT ON COLUMN api.curated_slicks.processing_git_tag IS 'Detection software release, if recorded.';
        COMMENT ON COLUMN api.curated_slicks.sea_ice_date IS 'Sea ice mask date, if recorded.';
        COMMENT ON COLUMN api.curated_slicks.vessel_analyzed_at IS 'Vessel analysis time in UTC, null if no completion recorded.';
        COMMENT ON COLUMN api.curated_slicks.infrastructure_analyzed_at IS 'Infrastructure analysis time in UTC, null if no completion recorded.';
        COMMENT ON COLUMN api.curated_slicks.length_m IS 'Long side of the oriented envelope in metres.';
        COMMENT ON COLUMN api.curated_slicks.perimeter_m IS 'Slick perimeter in metres.';
        COMMENT ON COLUMN api.curated_slicks.polsby_popper IS 'Compactness, 4 pi times area divided by squared perimeter.';
        COMMENT ON COLUMN api.curated_slicks.fill_factor IS 'Fraction of the oriented envelope covered by the slick.';
        COMMENT ON COLUMN api.curated_slicks.aspect_ratio_factor IS 'Unitless elongation factor, if recorded.';
        COMMENT ON COLUMN api.curated_slicks.review_confidence IS 'Confidence of the latest review, if recorded.';
        COMMENT ON COLUMN api.curated_slicks.max_source_score IS 'Maximum active, non-rejected collated score across all types, including hidden matches. Null if none scored.';
        COMMENT ON COLUMN api.curated_slicks.source_count IS 'Number of public matches, zero if none.';
        COMMENT ON COLUMN api.curated_slicks.verified_source_count IS 'Number of reviewer-verified public matches.';
        COMMENT ON COLUMN api.curated_slicks.source_ids IS 'Text IDs grouped by source type, empty object if no public matches.';

        COMMENT ON VIEW api.source_associations IS 'Positive or reviewer-verified candidate matches to curated slicks. These do not establish responsibility.';
        COMMENT ON COLUMN api.source_associations.id IS 'Unique match ID.';
        COMMENT ON COLUMN api.source_associations.slick_id IS 'ID in curated_slicks.';
        COMMENT ON COLUMN api.source_associations.source_type IS 'Code in source_type_catalog.';
        COMMENT ON COLUMN api.source_associations.source_ext_id IS 'Text ID within source_type, e.g. MMSI for VESSEL.';
        COMMENT ON COLUMN api.source_associations.source_rank IS 'Original rank before filtering, if available.';
        COMMENT ON COLUMN api.source_associations.source_score IS 'Collated score for this pair, null if unscored.';
        COMMENT ON COLUMN api.source_associations.source_verified IS 'True if verified, null if undecided. Rejected matches are excluded.';
        COMMENT ON COLUMN api.source_associations.source_reviewed_at IS 'Source review time in UTC, if recorded.';
        COMMENT ON COLUMN api.source_associations.source_review_confidence IS 'Source review confidence, if recorded.';
        COMMENT ON COLUMN api.source_associations.association_created_at IS 'Original match creation time in UTC. Rescoring does not reset it.';
        COMMENT ON COLUMN api.source_associations.source_git_hash IS 'Source analysis commit, if recorded.';
        COMMENT ON COLUMN api.source_associations.source_git_tag IS 'Source analysis release, if recorded.';
    """)
    for view in ("curated_slicks", "source_associations"):
        op.execute(f"""
            COMMENT ON COLUMN api.{view}.slick_timestamp IS 'Image acquisition time in UTC. Used by datetime.';
            COMMENT ON COLUMN api.{view}.geometry IS 'Slick footprint in WGS84.';
            COMMENT ON COLUMN api.{view}.scene_id IS 'Sentinel-1 scene identifier, if known.';
            COMMENT ON COLUMN api.{view}.area_m2 IS 'Slick area in square metres.';
            COMMENT ON COLUMN api.{view}.slick_confidence IS 'Geometric slick potential, null if unavailable.';
            COMMENT ON COLUMN api.{view}.classification IS 'Latest human class code, null if unreviewed.';
            COMMENT ON COLUMN api.{view}.classification_name IS 'Latest human class label, null if unreviewed.';
            COMMENT ON COLUMN api.{view}.reviewed_at IS 'Latest slick review time in UTC, null if unreviewed.';
            COMMENT ON COLUMN api.{view}.is_event_fragment IS 'Reviewer marked this as part of a larger event, null if unspecified.';
            COMMENT ON COLUMN api.{view}.slick_url IS 'Slick details in Cerulean.';
        """)


def downgrade() -> None:
    op.execute("""
        DROP VIEW api.source_catalog, api.source_associations, api.curated_slicks,
                  api.raw_detections, api.scene_inventory, api_private.candidates,
                  api.source_type_catalog, api.classification_catalog;
        DROP TRIGGER api_detection_version ON public.slick;
        DROP TRIGGER api_detection_version ON public.hitl_slick;
        DROP TRIGGER api_detection_version ON public.slick_to_source;
        DROP TRIGGER api_detection_version ON public.orchestrator_run;
        DROP TRIGGER api_detection_version ON public.sentinel1_grd;
        DROP TRIGGER api_detection_version ON public.source;
        DROP FUNCTION api_private.touch_detection();
        DROP TABLE api_private.detection_version;
        DROP INDEX public.idx_api_scene_geom, public.idx_api_scene_time, public.idx_api_raw_time;
        DROP SCHEMA api_private, api;
        DROP INDEX public.idx_api_source_type, public.idx_api_score,
                   public.idx_api_time, public.idx_api_review;
    """)
