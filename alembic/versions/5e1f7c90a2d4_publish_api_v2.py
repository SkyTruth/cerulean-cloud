"""Publish API v2: curated slicks, raw detections, sources, areas and scenes."""

from alembic import op

revision = "5e1f7c90a2d4"
down_revision = "9c73b5c1d2e4"
branch_labels = None
depends_on = None

_SOURCE_TYPES = "('VESSEL', 'INFRA', 'DARK', 'NATURAL')"
_AREA_TYPES = "ARRAY['EEZ', 'IHO', 'MPA']"

# A match is public when it scores above zero or a person verified it.
_PUBLIC_MATCH = """
    active AND hitl_verification IS NOT FALSE
    AND (collated_score > 0 OR hitl_verification IS TRUE)
"""

# A Sentinel-1 scene is local. Split a wrapped ring at the date line before
# planar bbox tests and GeoJSON serialization. Index the same expression.
_SCENE_GEOMETRY = """
    CASE WHEN ST_XMax(geometry::geometry) - ST_XMin(geometry::geometry) > 180
         THEN ST_WrapX(ST_ShiftLongitude(geometry::geometry), 180, -360)
         ELSE geometry::geometry END
"""

_INDEXES = {
    "idx_api_review": "hitl_slick (slick, update_time DESC, id DESC)",
    "idx_api_time": "slick (slick_timestamp, id)",
    # The screen reads every match of a slick. The other two start from a source.
    "idx_api_score": "slick_to_source (slick) INCLUDE (source, collated_score, hitl_verification) "
    "WHERE active AND hitl_verification IS NOT FALSE",
    "idx_api_match": f"slick_to_source (id) INCLUDE (slick, source) WHERE {_PUBLIC_MATCH}",
    "idx_api_source": f"slick_to_source (source, id) INCLUDE (slick) WHERE {_PUBLIC_MATCH}",
    "idx_api_type": "source (type, id)",
    # PostgreSQL 18.6 and 18.7 deparse AT TIME ZONE with different parentheses in indexes.
    "idx_api_scene_time": "sentinel1_grd (timezone('UTC', start_time), id)",
    "idx_api_scene_geom": f"sentinel1_grd USING gist (({_SCENE_GEOMETRY}))",
}

# The orchestrator and ASA first touch these tables in this order. Locking them
# the same way up front makes the migration wait for writers, never deadlock.
_WRITTEN_TABLES = """
    public.sentinel1_grd, public.slick, public.orchestrator_run, public.source,
    public.slick_to_source, public.hitl_slick, public.aoi
"""


def _family(root: str) -> str:
    # A top-level WITH prevents PostgreSQL from flattening the view. Keep
    # recursion inside each membership test so selective joins can start at
    # the matching source or area and look up just those slicks by ID.
    return f"""review.cls IN (
                     WITH RECURSIVE family AS (
                         SELECT id FROM public.cls WHERE short_name = '{root}'
                         UNION
                         SELECT c.id FROM public.cls c JOIN family f ON c.supercls = f.id
                     )
                     SELECT id FROM family
                 )"""


def _build_indexes() -> None:
    # Build on the live tables without blocking ingestion.
    with op.get_context().autocommit_block():
        conn = op.get_bind()
        for name, definition in _INDEXES.items():
            op.execute(
                f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {name} ON public.{definition}"
            )
            # IF NOT EXISTS also skips an invalid index left by an interrupted build.
            valid = conn.exec_driver_sql(
                f"SELECT indisvalid FROM pg_index WHERE indexrelid = 'public.{name}'::regclass"
            ).scalar()
            if not valid:
                raise RuntimeError(
                    f"Invalid index public.{name}. Confirm the build failed, "
                    "then drop the index concurrently and retry the migration."
                )


def upgrade() -> None:
    _build_indexes()
    # Only the transactional DDL needs a short lock budget. Do not interrupt
    # the concurrent index builds or leave an invalid index on a busy system.
    op.execute("SET LOCAL lock_timeout = '3s'")
    op.execute(f"LOCK TABLE {_WRITTEN_TABLES} IN SHARE ROW EXCLUSIVE MODE")
    _track_updates()
    _split_slicks_at_date_line()
    _serialize_exclusions()
    _publish_catalogs()
    _publish_detections()
    _publish_scenes()


def _track_updates() -> None:
    op.execute("""
        CREATE SCHEMA api;
        CREATE SCHEMA api_private;

        CREATE TABLE api_private.detection_version (
            slick_id bigint PRIMARY KEY REFERENCES public.slick(id) ON DELETE CASCADE,
            updated_at timestamptz NOT NULL,
            max_source_score float8
        );
        CREATE INDEX idx_api_detection_updated ON api_private.detection_version (updated_at, slick_id);
        CREATE INDEX idx_api_detection_score ON api_private.detection_version (max_source_score DESC NULLS LAST);

        -- VOLATILE reads the latest scores after a wait for another writer.
        CREATE FUNCTION api_private.best_score(bigint) RETURNS float8 LANGUAGE sql VOLATILE AS $$
            SELECT max(a.collated_score) FROM public.slick_to_source a
            JOIN public.source s ON s.id = a.source JOIN public.source_type t ON t.id = s.type
            WHERE a.slick = $1 AND a.active AND a.hitl_verification IS NOT FALSE AND t.short_name <> 'NATURAL'
        $$;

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
            -- Joining slick skips detections deleted in the same transaction.
            INSERT INTO api_private.detection_version AS v
            SELECT id, clock_timestamp(), api_private.best_score(id) FROM public.slick WHERE id = ANY(ids) ORDER BY id
            ON CONFLICT (slick_id) DO UPDATE SET updated_at = clock_timestamp(),
                max_source_score = api_private.best_score(v.slick_id)
            -- Write once per transaction. PostgreSQL rechecks the foreign key when
            -- a transaction updates its own row, and that waits for ASA's slick lock.
            WHERE v.xmin <> pg_current_xact_id()::xid;
            RETURN NULL;
        END $$;
        REVOKE ALL ON FUNCTION api_private.touch_detection() FROM PUBLIC;
    """)
    # Reviewers and ASA write the same matches in different orders. Touching the
    # shared version row at commit keeps it out of their lock order.
    # A migration that edits and then alters one of these tables must run
    # SET CONSTRAINTS ALL IMMEDIATE in between.
    for table, events in {
        "slick": """INSERT OR UPDATE OF slick_timestamp, geometry, active, orchestrator_run,
            create_time, cls, area, length, perimeter, polsby_popper, fill_factor,
            aspect_ratio_factor, geometric_slick_potential""",
        "hitl_slick": "INSERT OR DELETE OR UPDATE OF slick, cls, update_time",
        "slick_to_source": """INSERT OR DELETE OR UPDATE OF slick, source, active,
            collated_score, hitl_verification, rank, hitl_time""",
        "sentinel1_grd": "UPDATE OF scene_id",
        "source": "UPDATE OF type, ext_id",
        "orchestrator_run": "UPDATE OF git_tag, sentinel1_grd, sea_ice_date, asa_vessel_time",
    }.items():
        # Repeating a finished vessel comparison changes nothing public.
        condition = (
            """WHEN (OLD.git_tag IS DISTINCT FROM NEW.git_tag
                OR OLD.sentinel1_grd IS DISTINCT FROM NEW.sentinel1_grd
                OR OLD.sea_ice_date IS DISTINCT FROM NEW.sea_ice_date
                OR (OLD.asa_vessel_time IS NULL) <> (NEW.asa_vessel_time IS NULL))"""
            if table == "orchestrator_run"
            else ""
        )
        op.execute(f"""
            CREATE CONSTRAINT TRIGGER api_detection_version AFTER {events} ON public.{table}
            DEFERRABLE INITIALLY DEFERRED FOR EACH ROW {condition}
            EXECUTE FUNCTION api_private.touch_detection()
        """)


def _split_slicks_at_date_line() -> None:
    # Runs after slick_before_trigger, which measures the ring and matches areas
    # as if the ring spanned every longitude.
    op.execute("""
        CREATE FUNCTION public.split_slick_at_date_line() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            -- ST_WrapX nests a split MultiPolygon in a GeometryCollection.
            NEW.geometry := ST_Multi(ST_CollectionExtract(
                ST_WrapX(ST_ShiftLongitude(NEW.geometry::geometry), 180, -360), 3
            ));
            DELETE FROM public.slick_to_aoi WHERE slick = NEW.id;
            INSERT INTO public.slick_to_aoi (slick, aoi)
            SELECT DISTINCT NEW.id, c.id FROM public.aoi_chunks c
            WHERE ST_Intersects(NEW.geometry::geometry, c.geometry);
            RETURN NEW;
        END $$;

        CREATE TRIGGER slick_split_at_date_line BEFORE INSERT OR UPDATE OF geometry ON public.slick
        FOR EACH ROW
        WHEN (ST_XMax(NEW.geometry::geometry) - ST_XMin(NEW.geometry::geometry) > 180)
        EXECUTE FUNCTION public.split_slick_at_date_line();
    """)


def _serialize_exclusions() -> None:
    # A source and its first match can both be uncommitted. Coordinate on
    # the public source identity shared with the tag, even without a row ID.
    op.execute("""
        CREATE OR REPLACE FUNCTION public.apply_exc_state_to_slick_to_source()
        RETURNS trigger LANGUAGE plpgsql AS $$
        DECLARE
            v_source_ext_id text;
            v_source_type bigint;
        BEGIN
            SELECT s.ext_id, s.type INTO v_source_ext_id, v_source_type
            FROM public.source s WHERE s.id = NEW.source;
            IF v_source_ext_id IS NULL THEN
                RETURN NEW;
            END IF;
            -- ON CONFLICT also fires BEFORE INSERT for existing pairs. Their
            -- row lock already serializes them with an exclusion.
            IF (TG_OP = 'INSERT' OR NEW.source IS DISTINCT FROM OLD.source)
               AND NOT EXISTS (
                   SELECT 1 FROM public.slick_to_source
                   WHERE slick = NEW.slick AND source = NEW.source
               ) THEN
                PERFORM pg_advisory_xact_lock_shared(
                    hashtextextended(v_source_ext_id, v_source_type)
                );
            END IF;
            IF public.source_has_exc_tag(v_source_ext_id, v_source_type) THEN
                NEW.active := FALSE;
            END IF;
            RETURN NEW;
        END;
        $$;

        CREATE OR REPLACE FUNCTION public.sync_slick_to_source_active_for_source(
            p_source_ext_id text, p_source_type bigint
        )
        RETURNS void LANGUAGE plpgsql AS $$
        DECLARE
            v_should_be_active boolean;
            v_match_id bigint;
        BEGIN
            IF p_source_ext_id IS NULL OR p_source_type IS NULL THEN
                RETURN;
            END IF;

            -- Wait for first matches to commit. New pairs cannot appear while
            -- this source lock is held.
            PERFORM pg_advisory_xact_lock(
                hashtextextended(p_source_ext_id, p_source_type)
            );
            v_should_be_active := NOT public.source_has_exc_tag(
                p_source_ext_id, p_source_type
            );

            -- Lock each match before comparing it, so a concurrent ASA write to
            -- the same pair is seen. Slick order also orders the version rows.
            FOR v_match_id IN
                SELECT link.id FROM public.slick_to_source link
                JOIN public.source src ON src.id = link.source
                WHERE src.ext_id = p_source_ext_id AND src.type = p_source_type
                ORDER BY link.slick FOR UPDATE OF link
            LOOP
                UPDATE public.slick_to_source SET active = v_should_be_active
                WHERE id = v_match_id AND active IS DISTINCT FROM v_should_be_active;
            END LOOP;
        END;
        $$;
    """)


def _publish_catalogs() -> None:
    op.execute(f"""
        -- Public type codes are item IDs. Together with the existing source
        -- (ext_id, type) key this also makes infrastructure IDs unambiguous.
        CREATE UNIQUE INDEX idx_api_source_type ON public.source_type (short_name)
        WHERE short_name IN {_SOURCE_TYPES};
        CREATE UNIQUE INDEX idx_api_area_type ON public.aoi_type (short_name)
        WHERE short_name = ANY ({_AREA_TYPES});

        CREATE VIEW api.classification_catalog AS
        SELECT c.short_name AS id, c.long_name AS name, c.description,
               parent.short_name AS parent_id
        FROM public.cls c
        LEFT JOIN public.cls parent ON parent.id = c.supercls
        WHERE c.short_name IS NOT NULL;

        CREATE VIEW api.source_type_catalog AS
        SELECT t.short_name AS id, t.long_name AS name, ref.provider,
               ref.provider || '. ' || ref.dataset AS citation, ref.source_url,
               t.ext_id_name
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

        -- Publish only approved types. Advance the version together with rebuilt matches.
        CREATE TABLE api_private.area_publication (
            area_type text PRIMARY KEY CHECK (area_type <> 'USER'),
            area_version text NOT NULL
        );
        INSERT INTO api_private.area_publication
        SELECT unnest({_AREA_TYPES}), '1';

        -- Retain IDs when an old boundary is retired. Provider IDs need not be unique.
        CREATE TABLE api_private.area_identity (
            id bigint PRIMARY KEY,
            area_type text NOT NULL CHECK (area_type <> 'USER'),
            legacy_id bigint UNIQUE REFERENCES public.aoi(id) ON DELETE SET NULL
        );

        -- Public areas without an ID. Retired and replaced boundaries keep theirs.
        CREATE VIEW api_private.unpublished_areas AS
        SELECT a.id, p.area_type, a.name FROM public.aoi a
        JOIN public.aoi_type t ON t.id = a.type
        JOIN api_private.area_publication p ON p.area_type = t.short_name
        WHERE NOT EXISTS (SELECT FROM public.aoi_user WHERE aoi_id = a.id)
          AND NOT EXISTS (SELECT FROM api_private.area_identity i
                          WHERE i.id = a.id OR i.legacy_id = a.id);
        INSERT INTO api_private.area_identity
        SELECT id, area_type, id FROM api_private.unpublished_areas;

        -- Run after importing areas and their chunks. Match existing slicks and
        -- advance the version together so no search sees a half-matched area.
        CREATE FUNCTION api_private.publish_new_areas() RETURNS bigint
        LANGUAGE sql AS $$
            WITH added AS (
                INSERT INTO api_private.area_identity
                SELECT id, area_type, id FROM api_private.unpublished_areas
                RETURNING id, area_type
            ), matched AS (
                INSERT INTO public.slick_to_aoi (slick, aoi)
                SELECT DISTINCT s.id, c.id FROM added
                JOIN public.aoi_chunks c ON c.id = added.id
                JOIN public.slick s ON ST_Intersects(s.geometry::geometry, c.geometry)
                ON CONFLICT DO NOTHING
            ), versioned AS (
                UPDATE api_private.area_publication SET area_version = area_version::bigint + 1
                WHERE area_type IN (SELECT area_type FROM added)
            )
            SELECT count(*) FROM added
        $$;
        REVOKE ALL ON FUNCTION api_private.publish_new_areas() FROM PUBLIC;

        CREATE VIEW api.area_type_catalog AS
        SELECT p.area_type AS id, t.long_name AS name, t.citation, t.source_url, p.area_version,
               CASE WHEN p.area_type = 'MPA' THEN ARRAY['WDPAID'] ELSE ARRAY['MRGID'] END AS identifier_names,
               'intersection'::text AS match_method, 0::float8 AS buffer_m
        FROM api_private.area_publication p JOIN public.aoi_type t ON t.short_name = p.area_type;

        CREATE VIEW api_private.areas AS
        SELECT i.id, i.legacy_id, a.name, i.area_type, jsonb_strip_nulls(jsonb_build_object(
                   'MRGID', coalesce(e.mrgid, h.mrgid)::text, 'WDPAID', m.wdpaid::text
               )) AS identifiers, p.area_version
        FROM api_private.area_identity i
        JOIN api_private.area_publication p USING (area_type)
        JOIN public.aoi a ON a.id = i.legacy_id
        JOIN public.aoi_type t ON t.id = a.type AND t.short_name = i.area_type
        LEFT JOIN public.aoi_eez e ON e.aoi_id = a.id AND i.area_type = 'EEZ'
        LEFT JOIN public.aoi_iho h ON h.aoi_id = a.id AND i.area_type = 'IHO'
        LEFT JOIN public.aoi_mpa m ON m.aoi_id = a.id AND i.area_type = 'MPA'
        WHERE NOT EXISTS (SELECT FROM public.aoi_user WHERE aoi_id = a.id);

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

        -- Search by each sovereign name without duplicating catalog rows.
        CREATE VIEW api_private.area_search_terms AS
        SELECT a.id, unnest(e.sovereigns) AS name
        FROM api_private.areas a JOIN public.aoi_eez e ON e.aoi_id = a.legacy_id
        WHERE a.area_type = 'EEZ';

        -- Both search directions use the same visibility rules and recorded intersections.
        CREATE VIEW api_private.area_matches AS
        SELECT l.slick AS slick_id, a.id AS area_id, a.area_type, a.name AS area_name, a.area_version
        FROM public.slick_to_aoi l JOIN api_private.areas a ON a.legacy_id = l.aoi;
    """)


def _publish_detections() -> None:
    op.execute(f"""
        -- Share one visibility rule between the summary and the individual matches.
        CREATE VIEW api_private.candidates AS
        SELECT a.id, a.slick AS slick_id, t.short_name AS source_type,
               s.ext_id AS source_ext_id,
               a.rank AS source_rank, a.collated_score AS source_score,
               a.hitl_verification AS source_verified, a.hitl_time AS source_reviewed_at
        FROM public.slick_to_source a
        JOIN public.source s ON s.id = a.source
        JOIN public.source_type t ON t.id = s.type
        WHERE t.short_name IN {_SOURCE_TYPES}
          AND {_PUBLIC_MATCH};

        -- Raw rows, curated rows and scene counts share this decision. Automatic
        -- origin guesses never decide. A review of the slick never changes which
        -- individual matches are public.
        CREATE VIEW api_private.screened_detections AS
        SELECT s.id, s.orchestrator_run, s.active, s.slick_timestamp, s.geometry,
               s.create_time AS created_at, s.area AS area_m2, s.length AS length_m,
               s.perimeter AS perimeter_m, s.polsby_popper, s.fill_factor,
               s.aspect_ratio_factor, s.geometric_slick_potential,
               c.short_name AS classification, c.long_name AS classification_name,
               review.update_time AS reviewed_at, v.max_source_score, v.updated_at,
               CASE
                 WHEN NOT s.active THEN 'inactive'
                 WHEN {_family("NOT_OIL")} THEN 'reviewed_not_oil'
                 WHEN {_family("NATURAL")} THEN 'reviewed_natural'
                 WHEN {_family("ANTHRO")} THEN NULL
                 WHEN review.cls IS NULL AND automatic.short_name = 'LAND' THEN 'land_mask'
                 WHEN review.cls IS NULL AND automatic.short_name = 'SEA_ICE' THEN 'sea_ice_mask'
                 WHEN score.verified THEN NULL
                 WHEN score.max_source_score <= 0 THEN 'low_source_score'
                 WHEN score.max_source_score IS NULL AND s.geometric_slick_potential IS NULL
                     THEN 'missing_geometric_slick_potential'
                 WHEN score.max_source_score IS NULL AND s.geometric_slick_potential <= 0.8
                     THEN 'low_geometric_slick_potential'
               END AS curation_exclusion_reason
        FROM public.slick s
        LEFT JOIN public.cls automatic ON automatic.id = s.cls
        LEFT JOIN LATERAL (
            SELECT h.cls, h.update_time FROM public.hitl_slick h WHERE h.slick = s.id
            ORDER BY h.update_time DESC, h.id DESC LIMIT 1
        ) review ON true
        LEFT JOIN public.cls c ON c.id = review.cls
        -- A natural seep is no evidence of human-caused pollution, for or against.
        -- NOT IN loads the few seeps once. A join would look up every match's source.
        LEFT JOIN LATERAL (
            SELECT max(a.collated_score) AS max_source_score, bool_or(a.hitl_verification) AS verified
            FROM public.slick_to_source a
            WHERE a.slick = s.id AND a.active AND a.hitl_verification IS NOT FALSE
              AND a.source NOT IN (
                  SELECT id FROM public.source
                  WHERE type = (SELECT id FROM public.source_type WHERE short_name = 'NATURAL')
              )
        ) score ON true
        JOIN api_private.detection_version v ON v.slick_id = s.id;

        CREATE VIEW api.raw_detections AS
        SELECT s.id, s.slick_timestamp, s.geometry::geometry AS geometry,
               s.created_at, scene.scene_id, r.git_tag AS processing_git_tag, r.sea_ice_date,
               -- ASA compares only elongated slicks with vessel tracks. Keep the
               -- threshold in step with cloud_function_asa/main.py.
               CASE WHEN r.asa_vessel_time IS NULL THEN 'not_recorded'
                    WHEN s.aspect_ratio_factor <= 0.35 THEN 'skipped'
                    ELSE 'complete' END AS vessel_analysis,
               s.area_m2, s.length_m, s.perimeter_m, s.polsby_popper, s.fill_factor,
               s.aspect_ratio_factor, s.geometric_slick_potential,
               s.classification, s.classification_name, s.reviewed_at, s.max_source_score,
               'https://cerulean.skytruth.org/slicks/' || s.id AS slick_url,
               s.active, s.curation_exclusion_reason,
               s.curation_exclusion_reason IS NULL AS is_curated,
               matches.source_count,
               CASE WHEN s.reviewed_at IS NOT NULL THEN matches.verified_source_count END
                   AS verified_source_count,
               matches.source_ids, s.updated_at
        FROM api_private.screened_detections s
        LEFT JOIN public.orchestrator_run r ON r.id = s.orchestrator_run
        LEFT JOIN public.sentinel1_grd scene ON scene.id = r.sentinel1_grd
        LEFT JOIN LATERAL (
            SELECT COALESCE(sum(n), 0)::bigint AS source_count,
                   COALESCE(sum(verified), 0)::bigint AS verified_source_count,
                   COALESCE(jsonb_object_agg(source_type, ids), '{{}}') AS source_ids
            FROM (
                SELECT source_type, count(*) AS n, count(*) FILTER (WHERE source_verified) AS verified,
                       jsonb_agg(source_ext_id ORDER BY source_ext_id) AS ids
                FROM api_private.candidates WHERE slick_id = s.id GROUP BY source_type
            ) grouped
        ) matches ON s.curation_exclusion_reason IS NULL;

        CREATE VIEW api.curated_slicks AS
        SELECT id, slick_timestamp, geometry, created_at, scene_id, processing_git_tag,
               sea_ice_date, vessel_analysis, area_m2, length_m, perimeter_m, polsby_popper,
               fill_factor, aspect_ratio_factor, geometric_slick_potential, classification,
               classification_name, reviewed_at, max_source_score, source_count,
               verified_source_count, source_ids, slick_url, updated_at,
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

        CREATE VIEW api.area_associations AS
        SELECT m.slick_id || ':' || m.area_id AS id, m.*, s.slick_timestamp
        -- Order the matches before applying the curated screen to large areas.
        FROM (SELECT * FROM api_private.area_matches ORDER BY slick_id, area_id) m
        JOIN api.curated_slicks s ON s.id = m.slick_id;
    """)


def _publish_scenes() -> None:
    op.execute(f"""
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


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '3s'")
    op.execute(f"LOCK TABLE {_WRITTEN_TABLES} IN ACCESS EXCLUSIVE MODE")
    for table in (
        "slick",
        "hitl_slick",
        "slick_to_source",
        "sentinel1_grd",
        "source",
        "orchestrator_run",
    ):
        op.execute(f"DROP TRIGGER api_detection_version ON public.{table}")
    op.execute(f"""
        DROP SCHEMA api, api_private CASCADE;
        DROP TRIGGER slick_split_at_date_line ON public.slick;
        DROP FUNCTION public.split_slick_at_date_line();
        DROP INDEX {", ".join(f"public.{name}" for name in _INDEXES)},
                   public.idx_api_source_type, public.idx_api_area_type;
    """)
    op.execute("""
        CREATE OR REPLACE FUNCTION public.apply_exc_state_to_slick_to_source()
        RETURNS trigger LANGUAGE plpgsql AS $$
        DECLARE
            v_source_ext_id text;
            v_source_type bigint;
        BEGIN
            SELECT s.ext_id, s.type
            INTO v_source_ext_id, v_source_type
            FROM source s
            WHERE s.id = NEW.source;

            IF v_source_ext_id IS NULL THEN
                RETURN NEW;
            END IF;

            IF public.source_has_exc_tag(v_source_ext_id, v_source_type) THEN
                NEW.active := FALSE;
            END IF;

            RETURN NEW;
        END;
        $$;

        CREATE OR REPLACE FUNCTION public.sync_slick_to_source_active_for_source(
            p_source_ext_id text, p_source_type bigint
        )
        RETURNS void LANGUAGE plpgsql AS $$
        DECLARE
            v_should_be_active boolean;
        BEGIN
            IF p_source_ext_id IS NULL OR p_source_type IS NULL THEN
                RETURN;
            END IF;

            v_should_be_active := NOT public.source_has_exc_tag(
                p_source_ext_id,
                p_source_type
            );

            UPDATE slick_to_source sts
            SET active = v_should_be_active
            FROM source s
            WHERE s.ext_id = p_source_ext_id
              AND s.type = p_source_type
              AND sts.source = s.id
              AND sts.active IS DISTINCT FROM v_should_be_active;
        END;
        $$;
    """)
