--
-- PostgreSQL database dump
--

SET statement_timeout = 0;
SET lock_timeout = 0;
SET idle_in_transaction_session_timeout = 0;
SET transaction_timeout = 0;
SET client_encoding = 'UTF8';
SET standard_conforming_strings = on;
SELECT pg_catalog.set_config('search_path', '', false);
SET check_function_bodies = false;
SET xmloption = content;
SET client_min_messages = warning;
SET row_security = off;

--
-- Name: api; Type: SCHEMA; Schema: -; Owner: -
--

CREATE SCHEMA api;


--
-- Name: api_private; Type: SCHEMA; Schema: -; Owner: -
--

CREATE SCHEMA api_private;


--
-- Name: postgis; Type: EXTENSION; Schema: -; Owner: -
--

CREATE EXTENSION IF NOT EXISTS postgis WITH SCHEMA public;


--
-- Name: EXTENSION postgis; Type: COMMENT; Schema: -; Owner: -
--

COMMENT ON EXTENSION postgis IS 'PostGIS geometry, geography, and raster spatial types and functions';


--
-- Name: touch_detection(); Type: FUNCTION; Schema: api_private; Owner: -
--

CREATE FUNCTION api_private.touch_detection() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER
    SET search_path TO 'pg_catalog'
    AS $$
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


--
-- Name: apply_exc_state_to_slick_to_source(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.apply_exc_state_to_slick_to_source() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
        DECLARE
            v_source_ext_id text;
            v_source_type bigint;
        BEGIN
            SELECT s.ext_id, s.type INTO v_source_ext_id, v_source_type
            FROM public.source s WHERE s.id = NEW.source;
            IF v_source_ext_id IS NULL THEN
                RETURN NEW;
            END IF;
            
            -- ON CONFLICT also fires BEFORE INSERT for existing pairs. ASA
            -- already holds their parent, so never wait on the source there.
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


SET default_tablespace = '';

SET default_table_access_method = heap;

--
-- Name: cls; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.cls (
    id integer NOT NULL,
    short_name text,
    long_name text,
    supercls bigint,
    description text
);


--
-- Name: get_slick_subclses(bigint); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.get_slick_subclses(cls_id bigint) RETURNS SETOF public.cls
    LANGUAGE plpgsql
    AS $$
        BEGIN
            RETURN QUERY (
                WITH RECURSIVE recurse_clses_cte AS (
                    SELECT * FROM cls WHERE id = cls_id
                    UNION
                    SELECT nextcls.* FROM cls nextcls
                    JOIN recurse_clses_cte rc ON nextcls.supercls = rc.id
                )
                SELECT * FROM recurse_clses_cte
            );
        END;
        $$;


--
-- Name: get_slicks_by_aoi(text, double precision); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.get_slicks_by_aoi(aoi_id text, collation_threshold double precision DEFAULT NULL::double precision, OUT id integer, OUT linearity double precision, OUT slick_timestamp timestamp without time zone, OUT geometry public.geography, OUT machine_confidence double precision, OUT length double precision, OUT area double precision, OUT perimeter double precision, OUT centroid public.geography, OUT polsby_popper double precision, OUT fill_factor double precision, OUT centerlines json, OUT aspect_ratio_factor double precision, OUT hitl_cls integer, OUT hitl_cls_name text, OUT s1_scene_id character varying, OUT s1_geometry public.geography, OUT aoi_type_1_ids bigint[], OUT aoi_type_2_ids bigint[], OUT aoi_type_3_ids bigint[], OUT source_type_1_ids text[], OUT source_type_2_ids text[], OUT source_type_3_ids text[], OUT max_source_collated_score double precision, OUT slick_url text) RETURNS SETOF record
    LANGUAGE sql IMMUTABLE PARALLEL SAFE
    AS $$
        select distinct on (sp.id)
            sp.id,
            sp.linearity,
            sp.slick_timestamp,
            sp.geometry,
            sp.machine_confidence,
            sp.length,
            sp.area,
            sp.perimeter,
            sp.centroid,
            sp.polsby_popper,
            sp.fill_factor,
            sp.centerlines,
            sp.aspect_ratio_factor,
            sp.hitl_cls,
            sp.hitl_cls_name,
            sp.s1_scene_id,
            sp.s1_geometry,
            sp.aoi_type_1_ids,
            sp.aoi_type_2_ids,
            sp.aoi_type_3_ids,
            sp.source_type_1_ids,
            sp.source_type_2_ids,
            sp.source_type_3_ids,
            sp.max_source_collated_score,
            sp.slick_url
        FROM public.slick_plus sp
        JOIN slick_to_aoi sta ON sta.slick = sp.id
        WHERE sta.aoi = ANY(string_to_array(aoi_id, ',')::int[])
        AND (collation_threshold IS NULL OR sp.max_source_collated_score >= collation_threshold);
    $$;


--
-- Name: get_slicks_by_aoi_or_source(text, text, integer, double precision); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.get_slicks_by_aoi_or_source(aoi_id text DEFAULT 'NULL'::text, source_id text DEFAULT 'NULL'::text, source_rank integer DEFAULT 1, collation_threshold double precision DEFAULT NULL::double precision, OUT id integer, OUT linearity double precision, OUT slick_timestamp timestamp without time zone, OUT geometry public.geography, OUT machine_confidence double precision, OUT length double precision, OUT area double precision, OUT perimeter double precision, OUT centroid public.geography, OUT polsby_popper double precision, OUT fill_factor double precision, OUT centerlines json, OUT aspect_ratio_factor double precision, OUT hitl_cls integer, OUT hitl_cls_name text, OUT s1_scene_id character varying, OUT s1_geometry public.geography, OUT aoi_type_1_ids bigint[], OUT aoi_type_2_ids bigint[], OUT aoi_type_3_ids bigint[], OUT source_type_1_ids text[], OUT source_type_2_ids text[], OUT source_type_3_ids text[], OUT max_source_collated_score double precision, OUT slick_url text) RETURNS SETOF record
    LANGUAGE sql IMMUTABLE PARALLEL SAFE
    AS $$
        select distinct on (sp.id)
            sp.id,
            sp.linearity,
            sp.slick_timestamp,
            sp.geometry,
            sp.machine_confidence,
            sp.length,
            sp.area,
            sp.perimeter,
            sp.centroid,
            sp.polsby_popper,
            sp.fill_factor,
            sp.centerlines,
            sp.aspect_ratio_factor,
            sp.hitl_cls,
            sp.hitl_cls_name,
            sp.s1_scene_id,
            sp.s1_geometry,
            sp.aoi_type_1_ids,
            sp.aoi_type_2_ids,
            sp.aoi_type_3_ids,
            sp.source_type_1_ids,
            sp.source_type_2_ids,
            sp.source_type_3_ids,
            sp.max_source_collated_score,
            sp.slick_url
        FROM public.slick_plus sp
        LEFT JOIN slick_to_source sts
               ON sts.slick  = sp.id
              AND source_id  != 'NULL'
              AND sts.active
        LEFT JOIN slick_to_aoi sta
               ON sta.slick  = sp.id
              AND aoi_id     != 'NULL'
        WHERE  (source_id = 'NULL'
                OR sts.source = ANY (string_to_array(source_id, ',')::int[])
                AND sts.rank  <= source_rank)
          AND  (aoi_id   = 'NULL'
                OR sta.aoi  = ANY (string_to_array(aoi_id, ',')::int[]))
          AND  (collation_threshold IS NULL
                OR sp.max_source_collated_score >= collation_threshold);
    $$;


--
-- Name: get_slicks_by_source(text, integer, double precision); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.get_slicks_by_source(source_id text, source_rank integer DEFAULT 1, collation_threshold double precision DEFAULT NULL::double precision, OUT id integer, OUT linearity double precision, OUT slick_timestamp timestamp without time zone, OUT geometry public.geography, OUT machine_confidence double precision, OUT length double precision, OUT area double precision, OUT perimeter double precision, OUT centroid public.geography, OUT polsby_popper double precision, OUT fill_factor double precision, OUT centerlines json, OUT aspect_ratio_factor double precision, OUT hitl_cls integer, OUT hitl_cls_name text, OUT s1_scene_id character varying, OUT s1_geometry public.geography, OUT aoi_type_1_ids bigint[], OUT aoi_type_2_ids bigint[], OUT aoi_type_3_ids bigint[], OUT source_type_1_ids text[], OUT source_type_2_ids text[], OUT source_type_3_ids text[], OUT max_source_collated_score double precision, OUT slick_url text) RETURNS SETOF record
    LANGUAGE sql IMMUTABLE PARALLEL SAFE
    AS $$
        select distinct on (sp.id)
            sp.id,
            sp.linearity,
            sp.slick_timestamp,
            sp.geometry,
            sp.machine_confidence,
            sp.length,
            sp.area,
            sp.perimeter,
            sp.centroid,
            sp.polsby_popper,
            sp.fill_factor,
            sp.centerlines,
            sp.aspect_ratio_factor,
            sp.hitl_cls,
            sp.hitl_cls_name,
            sp.s1_scene_id,
            sp.s1_geometry,
            sp.aoi_type_1_ids,
            sp.aoi_type_2_ids,
            sp.aoi_type_3_ids,
            sp.source_type_1_ids,
            sp.source_type_2_ids,
            sp.source_type_3_ids,
            sp.max_source_collated_score,
            sp.slick_url
        FROM public.slick_plus sp
        JOIN slick_to_source sts ON sts.slick = sp.id AND sts.active
        WHERE sts.source = ANY(string_to_array(source_id, ',')::int[])
        AND (sts.rank <= source_rank)
        AND (collation_threshold IS NULL OR sp.max_source_collated_score >= collation_threshold);
    $$;


--
-- Name: slick_before_trigger_func(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.slick_before_trigger_func() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
        DECLARE
            timer timestamptz := clock_timestamp();
            _geog geography := NEW.geometry;
            _geom geometry;
            oriented_envelope geometry;
            oe_ring geometry;
            rec record;
        BEGIN
            RAISE NOTICE '---------------------------------------------------------';
            RAISE NOTICE 'In slick_before_trigger_func. %', (clock_timestamp() - timer)::interval;
            _geom := _geog::geometry;
            oriented_envelope := st_orientedenvelope(_geom);
            oe_ring := st_exteriorring(oriented_envelope);
            NEW.geometry_count := st_numgeometries(_geom);
            NEW.largest_area := (
                SELECT MAX(st_area((poly.geom)::geography))
                FROM st_dump(_geom) AS poly
            );
            NEW.median_area := (
                SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY st_area((poly.geom)::geography))
                FROM st_dump(_geom) AS poly
            );
            NEW.area := st_area(_geog);
            NEW.centroid := st_centroid(_geog);
            NEW.perimeter = st_perimeter(_geog);
            NEW.polsby_popper := 4.0 * pi() * NEW.area / (NEW.perimeter ^ 2.0);
            NEW.fill_factor := NEW.area / st_area(oriented_envelope::geography);
            NEW.length := GREATEST(
                st_distance(
                    st_pointn(oe_ring,1)::geography,
                    st_pointn(oe_ring,2)::geography
                ),
                st_distance(
                    st_pointn(oe_ring,2)::geography,
                    st_pointn(oe_ring,3)::geography
                )
            );
            RAISE NOTICE 'Calculated all generated fields. %', (clock_timestamp() - timer)::interval;
            NEW.cls := COALESCE(
                NEW.cls,
                (
                    SELECT cls.id
                    FROM cls
                    JOIN orchestrator_run ON NEW.orchestrator_run = orchestrator_run.id
                    JOIN LATERAL json_each_text((SELECT cls_map FROM model WHERE id = orchestrator_run.model))
                        m(key, value)
                        ON key::integer = NEW.inference_idx
                    WHERE cls.short_name = 
                CASE
                    WHEN value = 'BACKGROUND' THEN 'NOT_OIL'
                    ELSE value
                END

                    LIMIT 1
                )
            );
            RAISE NOTICE 'Calculated NEW.cls. %', (clock_timestamp() - timer)::interval;

            INSERT INTO slick_to_aoi(slick, aoi)
            SELECT DISTINCT NEW.id, aoi_chunks.id
            FROM aoi_chunks
            WHERE st_intersects(_geom, aoi_chunks.geometry);

            RAISE NOTICE 'Insert done to slick_to_aoi. %', (clock_timestamp() - timer)::interval;

            RETURN NEW;
        END;
        $$;


--
-- Name: slick_history(integer); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.slick_history(_slick_id integer) RETURNS TABLE(id integer, precursor_slicks integer[], create_time timestamp without time zone, active boolean)
    LANGUAGE sql
    AS $$
        WITH RECURSIVE ctename AS (
            SELECT id, precursor_slicks, create_time, active
            FROM slick
            WHERE id = _slick_id
            UNION ALL
            SELECT slick.id, slick.precursor_slicks, slick.create_time, slick.active
            FROM slick
            JOIN ctename ON slick.id = ANY(ctename.precursor_slicks)
        )
        SELECT * FROM ctename;
        $$;


--
-- Name: source_has_exc_tag(text, bigint); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.source_has_exc_tag(p_source_ext_id text, p_source_type bigint) RETURNS boolean
    LANGUAGE sql STABLE
    AS $$
            SELECT EXISTS (
                SELECT 1
                FROM source_to_tag stt
                JOIN tag t
                  ON t.id = stt.tag
                WHERE stt.source_ext_id = p_source_ext_id
                  AND stt.source_type = p_source_type
                  AND t.short_name = 'exc'
            );
        $$;


--
-- Name: sync_exc_tag_to_slick_to_source(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.sync_exc_tag_to_slick_to_source() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
        DECLARE
            v_exc_tag_id bigint;
        BEGIN
            SELECT id
            INTO v_exc_tag_id
            FROM tag
            WHERE short_name = 'exc';

            IF v_exc_tag_id IS NULL THEN
                IF TG_OP = 'DELETE' THEN
                    RETURN OLD;
                END IF;
                RETURN NEW;
            END IF;

            IF TG_OP = 'INSERT' THEN
                IF NEW.tag = v_exc_tag_id THEN
                    PERFORM public.sync_slick_to_source_active_for_source(
                        NEW.source_ext_id,
                        NEW.source_type
                    );
                END IF;
                RETURN NEW;
            END IF;

            IF TG_OP = 'DELETE' THEN
                IF OLD.tag = v_exc_tag_id THEN
                    PERFORM public.sync_slick_to_source_active_for_source(
                        OLD.source_ext_id,
                        OLD.source_type
                    );
                END IF;
                RETURN OLD;
            END IF;

            IF OLD.tag = v_exc_tag_id THEN
                PERFORM public.sync_slick_to_source_active_for_source(
                    OLD.source_ext_id,
                    OLD.source_type
                );
            END IF;

            IF NEW.tag = v_exc_tag_id THEN
                PERFORM public.sync_slick_to_source_active_for_source(
                    NEW.source_ext_id,
                    NEW.source_type
                );
            END IF;

            RETURN NEW;
        END;
        $$;


--
-- Name: sync_slick_to_source_active_for_source(text, bigint); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.sync_slick_to_source_active_for_source(p_source_ext_id text, p_source_type bigint) RETURNS void
    LANGUAGE plpgsql
    AS $$
        DECLARE
            v_should_be_active boolean;
            v_match_id bigint;
        BEGIN
            IF p_source_ext_id IS NULL OR p_source_type IS NULL THEN
                RETURN;
            END IF;

            -- Wait for first matches to commit before deciding which parents
            -- to lock. New pairs cannot appear while this source lock is held.
            PERFORM pg_advisory_xact_lock(
                hashtextextended(p_source_ext_id, p_source_type)
            );

            -- ASA locks a parent before touching its matches and version.
            -- NO KEY UPDATE permits the version foreign key's KEY SHARE.
            PERFORM 1 FROM public.slick parent
            JOIN public.slick_to_source link ON link.slick = parent.id
            JOIN public.source src ON src.id = link.source
            WHERE src.ext_id = p_source_ext_id AND src.type = p_source_type
            ORDER BY parent.id FOR NO KEY UPDATE OF parent;

            v_should_be_active := NOT public.source_has_exc_tag(
                p_source_ext_id, p_source_type
            );

            -- Each update touches detection_version. Match the order used
            -- by a processing-run update, irrespective of match insertion order.
            FOR v_match_id IN
                SELECT link.id FROM public.slick_to_source link
                JOIN public.source src ON src.id = link.source
                WHERE src.ext_id = p_source_ext_id AND src.type = p_source_type
                  AND link.active IS DISTINCT FROM v_should_be_active
                ORDER BY link.slick
            LOOP
                UPDATE public.slick_to_source SET active = v_should_be_active
                WHERE id = v_match_id;
            END LOOP;
        END;
        $$;


--
-- Name: slick_to_source; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.slick_to_source (
    id bigint NOT NULL,
    slick bigint NOT NULL,
    source bigint NOT NULL,
    active boolean NOT NULL,
    git_hash text,
    git_tag text,
    coincidence_score double precision,
    collated_score double precision,
    rank bigint,
    geojson_fc json NOT NULL,
    geometry public.geography(Geometry,4326) NOT NULL,
    create_time timestamp without time zone DEFAULT now() NOT NULL,
    hitl_verification boolean,
    hitl_confidence double precision,
    hitl_user bigint,
    hitl_time timestamp without time zone,
    hitl_notes text
);


--
-- Name: source; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.source (
    id bigint NOT NULL,
    type bigint NOT NULL,
    ext_id text NOT NULL
);


--
-- Name: source_type; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.source_type (
    id bigint NOT NULL,
    table_name text,
    long_name text,
    short_name text,
    citation text,
    ext_id_name text
);


--
-- Name: candidates; Type: VIEW; Schema: api_private; Owner: -
--

CREATE VIEW api_private.candidates AS
 SELECT a.id,
    a.slick AS slick_id,
    t.short_name AS source_type,
    s.ext_id AS source_ext_id,
    a.rank AS source_rank,
    a.collated_score AS source_score,
    a.hitl_verification AS source_verified,
    a.hitl_time AS source_reviewed_at,
    a.hitl_confidence AS source_review_confidence,
    a.create_time AS association_created_at,
    a.git_hash AS source_git_hash,
    a.git_tag AS source_git_tag
   FROM ((public.slick_to_source a
     JOIN public.source s ON ((s.id = a.source)))
     JOIN public.source_type t ON ((t.id = s.type)))
  WHERE ((t.short_name = ANY (ARRAY['VESSEL'::text, 'INFRA'::text, 'NATURAL'::text])) AND a.active AND (a.hitl_verification IS NOT FALSE) AND ((a.collated_score > (0)::double precision) OR (a.hitl_verification IS TRUE)));


--
-- Name: detection_version; Type: TABLE; Schema: api_private; Owner: -
--

CREATE TABLE api_private.detection_version (
    slick_id bigint NOT NULL,
    updated_at timestamp with time zone NOT NULL,
    revision bigint NOT NULL
);


--
-- Name: hitl_slick; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.hitl_slick (
    id bigint NOT NULL,
    slick bigint NOT NULL,
    "user" bigint NOT NULL,
    cls bigint NOT NULL,
    confidence double precision,
    update_time timestamp without time zone DEFAULT now() NOT NULL,
    is_duplicate boolean
);


--
-- Name: orchestrator_run; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.orchestrator_run (
    id bigint NOT NULL,
    inference_start_time timestamp without time zone NOT NULL,
    inference_end_time timestamp without time zone NOT NULL,
    base_tiles integer,
    offset_tiles integer,
    git_hash text,
    git_tag character varying(200),
    zoom integer,
    scale integer,
    success boolean,
    inference_run_logs text NOT NULL,
    geometry public.geography(Polygon,4326) NOT NULL,
    trigger bigint NOT NULL,
    model integer NOT NULL,
    sentinel1_grd bigint,
    asa_vessel_time timestamp without time zone,
    asa_infra_time timestamp without time zone,
    asa_dark_time timestamp without time zone,
    asa_natural_time timestamp without time zone,
    asa_batch_queued_at timestamp without time zone,
    sea_ice_date date
);


--
-- Name: sentinel1_grd; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sentinel1_grd (
    id bigint NOT NULL,
    scene_id character varying(200) NOT NULL,
    absolute_orbit_number integer,
    mode character varying(200),
    polarization character varying(200),
    scihub_ingestion_time timestamp without time zone,
    start_time timestamp without time zone NOT NULL,
    end_time timestamp without time zone NOT NULL,
    url text NOT NULL,
    geometry public.geography(Polygon,4326) NOT NULL
);


--
-- Name: slick; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.slick (
    id bigint NOT NULL,
    slick_timestamp timestamp without time zone NOT NULL,
    geometry public.geography(MultiPolygon,4326) NOT NULL,
    active boolean NOT NULL,
    orchestrator_run bigint NOT NULL,
    create_time timestamp without time zone DEFAULT now() NOT NULL,
    inference_idx integer NOT NULL,
    cls integer NOT NULL,
    hitl_cls bigint,
    machine_confidence double precision,
    precursor_slicks bigint[],
    notes text,
    centerlines json,
    aspect_ratio_factor double precision,
    length double precision,
    area double precision,
    perimeter double precision,
    centroid public.geography(Point,4326),
    polsby_popper double precision,
    fill_factor double precision,
    geometry_count integer,
    largest_area double precision,
    median_area double precision,
    geometric_slick_potential double precision,
    geom_3857_simplified public.geometry(Geometry,3857) GENERATED ALWAYS AS (public.st_simplifypreservetopology(public.st_transform((geometry)::public.geometry, 3857), (100)::double precision)) STORED,
    centroid_3857 public.geometry(Point,3857) GENERATED ALWAYS AS (public.st_transform((centroid)::public.geometry, 3857)) STORED,
    geom_3857 public.geometry(Geometry,3857) GENERATED ALWAYS AS (public.st_transform((geometry)::public.geometry, 3857)) STORED
);


--
-- Name: raw_detections; Type: VIEW; Schema: api; Owner: -
--

CREATE VIEW api.raw_detections AS
 SELECT d.id,
    d.slick_timestamp,
    d.geometry,
    d.created_at,
    d.scene_id,
    d.processing_git_tag,
    d.sea_ice_date,
    d.vessel_analyzed_at,
    d.infrastructure_analyzed_at,
    d.area_m2,
    d.length_m,
    d.perimeter_m,
    d.polsby_popper,
    d.fill_factor,
    d.aspect_ratio_factor,
    d.slick_confidence,
    d.classification,
    d.classification_name,
    d.reviewed_at,
    d.review_confidence,
    d.is_event_fragment,
    d.max_source_score,
    d.slick_url,
    d.active,
    d.automatic_classification,
    d.run_id,
    d.precursor_ids,
    d.exclusion_reason,
    d.is_curated,
    d.source_count,
    d.verified_source_count,
    d.source_ids,
    v.updated_at,
    COALESCE(v.revision, (0)::bigint) AS revision
   FROM (( SELECT d_1.id,
            d_1.slick_timestamp,
            d_1.geometry,
            d_1.created_at,
            d_1.scene_id,
            d_1.processing_git_tag,
            d_1.sea_ice_date,
            d_1.vessel_analyzed_at,
            d_1.infrastructure_analyzed_at,
            d_1.area_m2,
            d_1.length_m,
            d_1.perimeter_m,
            d_1.polsby_popper,
            d_1.fill_factor,
            d_1.aspect_ratio_factor,
            d_1.slick_confidence,
            d_1.classification,
            d_1.classification_name,
            d_1.reviewed_at,
            d_1.review_confidence,
            d_1.is_event_fragment,
            d_1.max_source_score,
            d_1.slick_url,
            d_1.active,
            d_1.automatic_classification,
            d_1.run_id,
            d_1.precursor_ids,
            d_1.exclusion_reason,
            (d_1.exclusion_reason IS NULL) AS is_curated,
            matches.source_count,
            matches.verified_source_count,
            matches.source_ids
           FROM (( SELECT s.id,
                    s.slick_timestamp,
                    (s.geometry)::public.geometry AS geometry,
                    s.create_time AS created_at,
                    scene.scene_id,
                    r.git_tag AS processing_git_tag,
                    r.sea_ice_date,
                    NULLIF(r.asa_vessel_time, '1970-01-01 00:00:00'::timestamp without time zone) AS vessel_analyzed_at,
                    NULLIF(r.asa_infra_time, '1970-01-01 00:00:00'::timestamp without time zone) AS infrastructure_analyzed_at,
                    s.area AS area_m2,
                    s.length AS length_m,
                    s.perimeter AS perimeter_m,
                    s.polsby_popper,
                    s.fill_factor,
                    s.aspect_ratio_factor,
                    s.geometric_slick_potential AS slick_confidence,
                    c.short_name AS classification,
                    c.long_name AS classification_name,
                    review.update_time AS reviewed_at,
                    review.confidence AS review_confidence,
                    review.is_duplicate AS is_event_fragment,
                    score.max_source_score,
                    (((('https://cerulean.skytruth.org/slicks/'::text || s.id) || '?slick_id='::text) || s.id) || '&utm_source=cerulean_api&utm_medium=referral&utm_campaign=slick_details'::text) AS slick_url,
                    s.active,
                    automatic.short_name AS automatic_classification,
                    s.orchestrator_run AS run_id,
                    s.precursor_slicks AS precursor_ids,
                        CASE
                            WHEN (NOT s.active) THEN 'inactive'::text
                            WHEN (COALESCE(review.cls, (s.cls)::bigint) IN ( WITH RECURSIVE excluded AS (
                                     SELECT cls.id
                                       FROM public.cls
                                      WHERE (cls.short_name = 'NOT_OIL'::text)
                                    UNION
                                     SELECT x.id
                                       FROM (public.cls x
                                         JOIN excluded e ON ((x.supercls = e.id)))
                                    )
                             SELECT excluded.id
                               FROM excluded)) THEN 'not_oil'::text
                            WHEN (score.max_source_score <= (0)::double precision) THEN 'nonpositive_score'::text
                            WHEN ((score.max_source_score IS NULL) AND ((s.geometric_slick_potential > (0.8)::double precision) IS NOT TRUE)) THEN 'low_or_missing_confidence'::text
                            ELSE NULL::text
                        END AS exclusion_reason
                   FROM ((((((public.slick s
                     LEFT JOIN public.orchestrator_run r ON ((r.id = s.orchestrator_run)))
                     LEFT JOIN public.sentinel1_grd scene ON ((scene.id = r.sentinel1_grd)))
                     LEFT JOIN public.cls automatic ON ((automatic.id = s.cls)))
                     LEFT JOIN LATERAL ( SELECT h.cls,
                            h.update_time,
                            h.confidence,
                            h.is_duplicate
                           FROM public.hitl_slick h
                          WHERE (h.slick = s.id)
                          ORDER BY h.update_time DESC, h.id DESC
                         LIMIT 1) review ON (true))
                     LEFT JOIN public.cls c ON ((c.id = review.cls)))
                     LEFT JOIN LATERAL ( SELECT a.collated_score AS max_source_score
                           FROM public.slick_to_source a
                          WHERE ((a.slick = s.id) AND a.active AND (a.hitl_verification IS NOT FALSE) AND (a.collated_score IS NOT NULL))
                          ORDER BY a.collated_score DESC
                         LIMIT 1) score ON (true))) d_1
             LEFT JOIN LATERAL ( SELECT (COALESCE(sum(grouped.n), (0)::numeric))::bigint AS source_count,
                    (COALESCE(sum(grouped.verified), (0)::numeric))::bigint AS verified_source_count,
                    COALESCE(jsonb_object_agg(grouped.source_type, grouped.ids), '{}'::jsonb) AS source_ids
                   FROM ( SELECT candidates.source_type,
                            count(*) AS n,
                            count(*) FILTER (WHERE candidates.source_verified) AS verified,
                            jsonb_agg(candidates.source_ext_id ORDER BY candidates.source_ext_id) AS ids
                           FROM api_private.candidates
                          WHERE (candidates.slick_id = d_1.id)
                          GROUP BY candidates.source_type) grouped) matches ON ((d_1.exclusion_reason IS NULL)))) d
     LEFT JOIN api_private.detection_version v ON ((v.slick_id = d.id)));


--
-- Name: VIEW raw_detections; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON VIEW api.raw_detections IS 'All retained detection records, including inactive rows and false positives. Use curated_slicks for investigations.';


--
-- Name: COLUMN raw_detections.precursor_ids; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.raw_detections.precursor_ids IS 'Recorded prior detection IDs only. Null means unknown.';


--
-- Name: COLUMN raw_detections.exclusion_reason; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.raw_detections.exclusion_reason IS 'First failing condition: inactive, not_oil, nonpositive_score or low_or_missing_confidence. Null for curated rows.';


--
-- Name: COLUMN raw_detections.updated_at; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.raw_detections.updated_at IS 'Latest tracked detection, review, match or processing write. Null before tracking.';


--
-- Name: COLUMN raw_detections.revision; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.raw_detections.revision IS 'Per-detection write counter since tracking began. Zero for untouched older records.';


--
-- Name: curated_slicks; Type: VIEW; Schema: api; Owner: -
--

CREATE VIEW api.curated_slicks AS
 SELECT id,
    slick_timestamp,
    geometry,
    created_at,
    scene_id,
    processing_git_tag,
    sea_ice_date,
    vessel_analyzed_at,
    infrastructure_analyzed_at,
    area_m2,
    length_m,
    perimeter_m,
    polsby_popper,
    fill_factor,
    aspect_ratio_factor,
    slick_confidence,
    classification,
    classification_name,
    reviewed_at,
    review_confidence,
    is_event_fragment,
    max_source_score,
    source_count,
    verified_source_count,
    source_ids,
    slick_url,
    updated_at
   FROM api.raw_detections
  WHERE (active AND is_curated);


--
-- Name: VIEW curated_slicks; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON VIEW api.curated_slicks IS 'Active slicks outside the reviewed or automatic Not Oil subtree. Requires a positive source score or, only without a score, slick confidence above 0.8.';


--
-- Name: COLUMN curated_slicks.id; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.id IS 'Slick ID. Reprocessing can replace this ID.';


--
-- Name: COLUMN curated_slicks.slick_timestamp; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.slick_timestamp IS 'Image acquisition time in UTC. Used by datetime.';


--
-- Name: COLUMN curated_slicks.geometry; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.geometry IS 'Slick footprint in WGS84.';


--
-- Name: COLUMN curated_slicks.created_at; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.created_at IS 'Slick record creation time in UTC.';


--
-- Name: COLUMN curated_slicks.scene_id; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.scene_id IS 'Sentinel-1 scene identifier, if known.';


--
-- Name: COLUMN curated_slicks.processing_git_tag; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.processing_git_tag IS 'Detection software release, if recorded.';


--
-- Name: COLUMN curated_slicks.sea_ice_date; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.sea_ice_date IS 'Sea ice mask date, if recorded.';


--
-- Name: COLUMN curated_slicks.vessel_analyzed_at; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.vessel_analyzed_at IS 'Vessel analysis time in UTC, null if no completion recorded.';


--
-- Name: COLUMN curated_slicks.infrastructure_analyzed_at; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.infrastructure_analyzed_at IS 'Infrastructure analysis time in UTC, null if no completion recorded.';


--
-- Name: COLUMN curated_slicks.area_m2; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.area_m2 IS 'Slick area in square metres.';


--
-- Name: COLUMN curated_slicks.length_m; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.length_m IS 'Long side of the oriented envelope in metres.';


--
-- Name: COLUMN curated_slicks.perimeter_m; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.perimeter_m IS 'Slick perimeter in metres.';


--
-- Name: COLUMN curated_slicks.polsby_popper; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.polsby_popper IS 'Compactness, 4 pi times area divided by squared perimeter.';


--
-- Name: COLUMN curated_slicks.fill_factor; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.fill_factor IS 'Fraction of the oriented envelope covered by the slick.';


--
-- Name: COLUMN curated_slicks.aspect_ratio_factor; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.aspect_ratio_factor IS 'Unitless elongation factor, if recorded.';


--
-- Name: COLUMN curated_slicks.slick_confidence; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.slick_confidence IS 'Geometric slick potential, null if unavailable.';


--
-- Name: COLUMN curated_slicks.classification; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.classification IS 'Latest human class code, null if unreviewed.';


--
-- Name: COLUMN curated_slicks.classification_name; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.classification_name IS 'Latest human class label, null if unreviewed.';


--
-- Name: COLUMN curated_slicks.reviewed_at; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.reviewed_at IS 'Latest slick review time in UTC, null if unreviewed.';


--
-- Name: COLUMN curated_slicks.review_confidence; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.review_confidence IS 'Confidence of the latest review, if recorded.';


--
-- Name: COLUMN curated_slicks.is_event_fragment; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.is_event_fragment IS 'Reviewer marked this as part of a larger event, null if unspecified.';


--
-- Name: COLUMN curated_slicks.max_source_score; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.max_source_score IS 'Maximum active, non-rejected collated score across all types, including hidden matches. Null if none scored.';


--
-- Name: COLUMN curated_slicks.source_count; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.source_count IS 'Number of public matches, zero if none.';


--
-- Name: COLUMN curated_slicks.verified_source_count; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.verified_source_count IS 'Number of reviewer-verified public matches.';


--
-- Name: COLUMN curated_slicks.source_ids; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.source_ids IS 'Text IDs grouped by source type, empty object if no public matches.';


--
-- Name: COLUMN curated_slicks.slick_url; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.slick_url IS 'Slick details in Cerulean.';


--
-- Name: COLUMN curated_slicks.updated_at; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.curated_slicks.updated_at IS 'Latest tracked write to the detection, reviews, matches or processing. Null before tracking.';


--
-- Name: area_identity; Type: TABLE; Schema: api_private; Owner: -
--

CREATE TABLE api_private.area_identity (
    id bigint NOT NULL,
    area_type text NOT NULL,
    legacy_id bigint,
    CONSTRAINT area_identity_area_type_check CHECK ((area_type <> 'USER'::text))
);


--
-- Name: area_publication; Type: TABLE; Schema: api_private; Owner: -
--

CREATE TABLE api_private.area_publication (
    area_type text NOT NULL,
    area_version text NOT NULL,
    CONSTRAINT area_publication_area_type_check CHECK ((area_type <> 'USER'::text))
);


--
-- Name: aoi; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.aoi (
    id bigint NOT NULL,
    type bigint NOT NULL,
    name text NOT NULL,
    geometry public.geography(MultiPolygon,4326) NOT NULL
);


--
-- Name: aoi_eez; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.aoi_eez (
    aoi_id bigint NOT NULL,
    mrgid integer,
    sovereigns text[]
);


--
-- Name: aoi_iho; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.aoi_iho (
    aoi_id bigint NOT NULL,
    mrgid integer
);


--
-- Name: aoi_mpa; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.aoi_mpa (
    aoi_id bigint NOT NULL,
    wdpaid integer,
    desig text,
    desig_type text,
    status_yr integer,
    mang_auth text,
    parent_iso text
);


--
-- Name: aoi_type; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.aoi_type (
    id bigint NOT NULL,
    table_name text NOT NULL,
    long_name text,
    short_name text,
    source_url text,
    citation text,
    update_time timestamp without time zone DEFAULT now()
);


--
-- Name: aoi_user; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.aoi_user (
    aoi_id bigint NOT NULL,
    "user" bigint,
    create_time timestamp without time zone DEFAULT now()
);


--
-- Name: areas; Type: VIEW; Schema: api_private; Owner: -
--

CREATE VIEW api_private.areas AS
 SELECT i.id,
    i.legacy_id,
    a.name,
    i.area_type,
    jsonb_strip_nulls(jsonb_build_object('MRGID', (COALESCE(e.mrgid, h.mrgid))::text, 'WDPAID', (m.wdpaid)::text)) AS identifiers,
    p.area_version
   FROM ((((((api_private.area_identity i
     JOIN api_private.area_publication p USING (area_type))
     JOIN public.aoi a ON ((a.id = i.legacy_id)))
     JOIN public.aoi_type t ON (((t.id = a.type) AND (t.short_name = i.area_type))))
     LEFT JOIN public.aoi_eez e ON (((e.aoi_id = a.id) AND (i.area_type = 'EEZ'::text))))
     LEFT JOIN public.aoi_iho h ON (((h.aoi_id = a.id) AND (i.area_type = 'IHO'::text))))
     LEFT JOIN public.aoi_mpa m ON (((m.aoi_id = a.id) AND (i.area_type = 'MPA'::text))))
  WHERE (NOT (EXISTS ( SELECT
           FROM public.aoi_user
          WHERE (aoi_user.aoi_id = a.id))));


--
-- Name: slick_to_aoi; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.slick_to_aoi (
    slick bigint NOT NULL,
    aoi bigint NOT NULL
);


--
-- Name: area_matches; Type: VIEW; Schema: api_private; Owner: -
--

CREATE VIEW api_private.area_matches AS
 SELECT l.slick AS slick_id,
    a.id AS area_id,
    a.area_type,
    a.name AS area_name,
    a.area_version,
    'intersection'::text AS match_type,
    (0)::double precision AS distance_m
   FROM (public.slick_to_aoi l
     JOIN api_private.areas a ON ((a.legacy_id = l.aoi)));


--
-- Name: area_associations; Type: VIEW; Schema: api; Owner: -
--

CREATE VIEW api.area_associations AS
 SELECT ((m.slick_id || ':'::text) || m.area_id) AS id,
    m.slick_id,
    m.area_id,
    m.area_type,
    m.area_name,
    m.area_version,
    m.match_type,
    m.distance_m,
    s.slick_timestamp
   FROM (( SELECT area_matches.slick_id,
            area_matches.area_id,
            area_matches.area_type,
            area_matches.area_name,
            area_matches.area_version,
            area_matches.match_type,
            area_matches.distance_m
           FROM api_private.area_matches
          ORDER BY area_matches.slick_id, area_matches.area_id) m
     JOIN api.curated_slicks s ON ((s.id = m.slick_id)));


--
-- Name: area_catalog; Type: VIEW; Schema: api; Owner: -
--

CREATE VIEW api.area_catalog AS
 SELECT id,
    name,
    area_type,
    identifiers,
    area_version
   FROM api_private.areas;


--
-- Name: area_type_catalog; Type: VIEW; Schema: api; Owner: -
--

CREATE VIEW api.area_type_catalog AS
 SELECT p.area_type AS id,
    t.long_name AS name,
    t.citation,
    t.source_url,
    p.area_version
   FROM (api_private.area_publication p
     JOIN public.aoi_type t ON ((t.short_name = p.area_type)));


--
-- Name: classification_catalog; Type: VIEW; Schema: api; Owner: -
--

CREATE VIEW api.classification_catalog AS
 SELECT c.short_name AS id,
    c.long_name AS name,
    c.description,
    parent.short_name AS parent_id
   FROM (public.cls c
     LEFT JOIN public.cls parent ON ((parent.id = c.supercls)))
  WHERE (c.short_name IS NOT NULL);


--
-- Name: VIEW classification_catalog; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON VIEW api.classification_catalog IS 'Human review classes and their parent classes.';


--
-- Name: COLUMN classification_catalog.id; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.classification_catalog.id IS 'Class code used by classification.';


--
-- Name: COLUMN classification_catalog.name; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.classification_catalog.name IS 'Class label.';


--
-- Name: COLUMN classification_catalog.description; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.classification_catalog.description IS 'Meaning of this class, if available.';


--
-- Name: COLUMN classification_catalog.parent_id; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.classification_catalog.parent_id IS 'Parent class code, null at the root.';


--
-- Name: scene_inventory; Type: VIEW; Schema: api; Owner: -
--

CREATE VIEW api.scene_inventory AS
 SELECT g.id,
    g.scene_id,
    (g.start_time AT TIME ZONE 'UTC'::text) AS start_time,
    (g.end_time AT TIME ZONE 'UTC'::text) AS end_time,
        CASE
            WHEN ((public.st_xmax(((g.geometry)::public.geometry)::public.box3d) - public.st_xmin(((g.geometry)::public.geometry)::public.box3d)) > (180)::double precision) THEN public.st_wrapx(public.st_shiftlongitude((g.geometry)::public.geometry), (180)::double precision, ('-360'::integer)::double precision)
            ELSE (g.geometry)::public.geometry
        END AS geometry,
    g.absolute_orbit_number,
    g.mode,
    g.polarization,
    r.id AS run_id,
    r.git_tag AS processing_git_tag,
        CASE
            WHEN (r.id IS NULL) THEN 'no_run'::text
            WHEN r.success THEN 'succeeded'::text
            WHEN (NOT r.success) THEN 'failed'::text
            ELSE 'unknown'::text
        END AS processing_status,
        CASE
            WHEN (r.success IS NOT NULL) THEN r.inference_end_time
            ELSE NULL::timestamp without time zone
        END AS processed_at,
        CASE
            WHEN r.success THEN ( SELECT count(*) AS count
               FROM public.slick s
              WHERE (s.orchestrator_run = r.id))
            ELSE NULL::bigint
        END AS detection_count,
    r.asa_vessel_time AS vessel_analyzed_at,
    r.asa_infra_time AS infrastructure_analyzed_at,
        CASE
            WHEN ((r.asa_vessel_time IS NOT NULL) AND (r.asa_infra_time IS NOT NULL)) THEN 'complete'::text
            WHEN ((r.asa_vessel_time IS NOT NULL) OR (r.asa_infra_time IS NOT NULL)) THEN 'partial'::text
            ELSE 'unrecorded'::text
        END AS analysis_status
   FROM (public.sentinel1_grd g
     LEFT JOIN LATERAL ( SELECT orchestrator_run.id,
            orchestrator_run.git_tag,
            orchestrator_run.success,
            orchestrator_run.inference_end_time,
            NULLIF(orchestrator_run.asa_vessel_time, '1970-01-01 00:00:00'::timestamp without time zone) AS asa_vessel_time,
            NULLIF(orchestrator_run.asa_infra_time, '1970-01-01 00:00:00'::timestamp without time zone) AS asa_infra_time
           FROM public.orchestrator_run
          WHERE (orchestrator_run.sentinel1_grd = g.id)
          ORDER BY orchestrator_run.inference_start_time DESC, orchestrator_run.id DESC
         LIMIT 1) r ON (true));


--
-- Name: VIEW scene_inventory; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON VIEW api.scene_inventory IS 'Recorded Sentinel-1 scenes and the latest processing attempt for each. Includes scenes without detections.';


--
-- Name: COLUMN scene_inventory.start_time; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.scene_inventory.start_time IS 'Acquisition start in UTC. Used by datetime.';


--
-- Name: COLUMN scene_inventory.detection_count; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.scene_inventory.detection_count IS 'Retained raw detections for the latest attempt. Null unless that attempt succeeded.';


--
-- Name: COLUMN scene_inventory.analysis_status; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.scene_inventory.analysis_status IS 'Recorded completion of vessel and infrastructure analyses, independent of processing status.';


--
-- Name: source_associations; Type: VIEW; Schema: api; Owner: -
--

CREATE VIEW api.source_associations AS
 SELECT a.id,
    a.slick_id,
    s.slick_timestamp,
    a.source_type,
    a.source_ext_id,
    a.source_rank,
    a.source_score,
    a.source_verified,
    a.source_reviewed_at,
    a.source_review_confidence,
    a.association_created_at,
    a.source_git_hash,
    a.source_git_tag,
    s.scene_id,
    s.geometry,
    s.area_m2,
    s.slick_confidence,
    s.classification,
    s.classification_name,
    s.reviewed_at,
    s.is_event_fragment,
    s.slick_url,
    s.updated_at
   FROM (api_private.candidates a
     JOIN api.curated_slicks s ON ((s.id = a.slick_id)));


--
-- Name: VIEW source_associations; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON VIEW api.source_associations IS 'Positive or reviewer-verified candidate matches to curated slicks. These do not establish responsibility.';


--
-- Name: COLUMN source_associations.id; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.id IS 'Unique match ID.';


--
-- Name: COLUMN source_associations.slick_id; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.slick_id IS 'ID in curated_slicks.';


--
-- Name: COLUMN source_associations.slick_timestamp; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.slick_timestamp IS 'Image acquisition time in UTC. Used by datetime.';


--
-- Name: COLUMN source_associations.source_type; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.source_type IS 'Code in source_type_catalog.';


--
-- Name: COLUMN source_associations.source_ext_id; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.source_ext_id IS 'Text ID within source_type, e.g. MMSI for VESSEL.';


--
-- Name: COLUMN source_associations.source_rank; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.source_rank IS 'Original rank before filtering, if available.';


--
-- Name: COLUMN source_associations.source_score; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.source_score IS 'Collated score for this pair, null if unscored.';


--
-- Name: COLUMN source_associations.source_verified; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.source_verified IS 'True if verified, null if undecided. Rejected matches are excluded.';


--
-- Name: COLUMN source_associations.source_reviewed_at; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.source_reviewed_at IS 'Source review time in UTC, if recorded.';


--
-- Name: COLUMN source_associations.source_review_confidence; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.source_review_confidence IS 'Source review confidence, if recorded.';


--
-- Name: COLUMN source_associations.association_created_at; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.association_created_at IS 'Original match creation time in UTC. Rescoring does not reset it.';


--
-- Name: COLUMN source_associations.source_git_hash; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.source_git_hash IS 'Source analysis commit, if recorded.';


--
-- Name: COLUMN source_associations.source_git_tag; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.source_git_tag IS 'Source analysis release, if recorded.';


--
-- Name: COLUMN source_associations.scene_id; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.scene_id IS 'Sentinel-1 scene identifier, if known.';


--
-- Name: COLUMN source_associations.geometry; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.geometry IS 'Slick footprint in WGS84.';


--
-- Name: COLUMN source_associations.area_m2; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.area_m2 IS 'Slick area in square metres.';


--
-- Name: COLUMN source_associations.slick_confidence; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.slick_confidence IS 'Geometric slick potential, null if unavailable.';


--
-- Name: COLUMN source_associations.classification; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.classification IS 'Latest human class code, null if unreviewed.';


--
-- Name: COLUMN source_associations.classification_name; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.classification_name IS 'Latest human class label, null if unreviewed.';


--
-- Name: COLUMN source_associations.reviewed_at; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.reviewed_at IS 'Latest slick review time in UTC, null if unreviewed.';


--
-- Name: COLUMN source_associations.is_event_fragment; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.is_event_fragment IS 'Reviewer marked this as part of a larger event, null if unspecified.';


--
-- Name: COLUMN source_associations.slick_url; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.slick_url IS 'Slick details in Cerulean.';


--
-- Name: COLUMN source_associations.updated_at; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_associations.updated_at IS 'Shared with the parent detection and all its matches. Null before tracking.';


--
-- Name: source_infra; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.source_infra (
    source_id bigint NOT NULL,
    geometry public.geography(Point,4326) NOT NULL,
    ext_name text,
    operator text,
    sovereign text,
    orig_yr timestamp without time zone,
    last_known_status text,
    first_detection timestamp without time zone,
    last_detection timestamp without time zone,
    mmsi text
);


--
-- Name: source_catalog; Type: VIEW; Schema: api; Owner: -
--

CREATE VIEW api.source_catalog AS
 SELECT s.ext_id AS id,
    t.short_name AS source_type,
    s.ext_id AS source_ext_id,
    (i.geometry)::public.geometry AS geometry
   FROM ((public.source s
     JOIN public.source_type t ON ((t.id = s.type)))
     JOIN public.source_infra i ON ((i.source_id = s.id)))
  WHERE ((t.short_name = 'INFRA'::text) AND (EXISTS ( SELECT 1
           FROM api.source_associations a
          WHERE ((a.source_type = 'INFRA'::text) AND (a.source_ext_id = s.ext_id)))));


--
-- Name: VIEW source_catalog; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON VIEW api.source_catalog IS 'Infrastructure with a public match to a curated slick.';


--
-- Name: COLUMN source_catalog.id; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_catalog.id IS 'Infrastructure ID from source_ids.INFRA.';


--
-- Name: COLUMN source_catalog.source_type; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_catalog.source_type IS 'INFRA for every catalog entry.';


--
-- Name: COLUMN source_catalog.source_ext_id; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_catalog.source_ext_id IS 'Structure ID as text.';


--
-- Name: COLUMN source_catalog.geometry; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_catalog.geometry IS 'Infrastructure location in WGS84.';


--
-- Name: source_type_catalog; Type: VIEW; Schema: api; Owner: -
--

CREATE VIEW api.source_type_catalog AS
 SELECT short_name AS id,
    long_name AS name,
    citation,
    ext_id_name
   FROM public.source_type
  WHERE (short_name = ANY (ARRAY['VESSEL'::text, 'INFRA'::text, 'NATURAL'::text]));


--
-- Name: VIEW source_type_catalog; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON VIEW api.source_type_catalog IS 'Source types available in public matches.';


--
-- Name: COLUMN source_type_catalog.id; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_type_catalog.id IS 'Code used by source_type and source_ids.';


--
-- Name: COLUMN source_type_catalog.name; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_type_catalog.name IS 'Source type label.';


--
-- Name: COLUMN source_type_catalog.citation; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_type_catalog.citation IS 'Provider or dataset credit.';


--
-- Name: COLUMN source_type_catalog.ext_id_name; Type: COMMENT; Schema: api; Owner: -
--

COMMENT ON COLUMN api.source_type_catalog.ext_id_name IS 'Meaning of source_ext_id for this type.';


--
-- Name: area_search_terms; Type: VIEW; Schema: api_private; Owner: -
--

CREATE VIEW api_private.area_search_terms AS
 SELECT a.id,
    unnest(e.sovereigns) AS name
   FROM (api_private.areas a
     JOIN public.aoi_eez e ON ((e.aoi_id = a.legacy_id)))
  WHERE (a.area_type = 'EEZ'::text);


--
-- Name: accounts; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.accounts (
    id bigint NOT NULL,
    "userId" bigint NOT NULL,
    "providerId" text NOT NULL,
    "accountId" text NOT NULL,
    "refreshToken" text,
    "accessToken" text,
    "accessTokenExpiresAt" timestamp without time zone,
    "idToken" text,
    scope text,
    "createdAt" timestamp without time zone DEFAULT now(),
    "updatedAt" timestamp without time zone DEFAULT now(),
    "refreshTokenExpiresAt" timestamp without time zone,
    password text
);


--
-- Name: accounts_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.accounts_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: accounts_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.accounts_id_seq OWNED BY public.accounts.id;


--
-- Name: alembic_version; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.alembic_version (
    version_num character varying(32) NOT NULL
);


--
-- Name: aoi_chunks; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.aoi_chunks (
    id bigint,
    geometry public.geometry(Polygon,4326) NOT NULL
);


--
-- Name: aoi_i18n; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.aoi_i18n (
    aoi_id bigint NOT NULL,
    locale text NOT NULL,
    name text NOT NULL,
    status text DEFAULT 'published'::text NOT NULL,
    quality text DEFAULT 'human'::text NOT NULL,
    source_checksum text NOT NULL,
    updated_by bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_aoi_i18n_name_not_empty CHECK ((name <> ''::text)),
    CONSTRAINT ck_aoi_i18n_quality CHECK ((quality = ANY (ARRAY['human'::text, 'machine'::text, 'machine_reviewed'::text]))),
    CONSTRAINT ck_aoi_i18n_status CHECK ((status = ANY (ARRAY['draft'::text, 'reviewed'::text, 'published'::text])))
);


--
-- Name: aoi_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.aoi_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: aoi_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.aoi_id_seq OWNED BY public.aoi.id;


--
-- Name: aoi_type_i18n; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.aoi_type_i18n (
    aoi_type_id bigint NOT NULL,
    locale text NOT NULL,
    long_name text,
    citation text,
    status text DEFAULT 'published'::text NOT NULL,
    quality text DEFAULT 'human'::text NOT NULL,
    source_checksum text NOT NULL,
    updated_by bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_aoi_type_i18n_has_translation CHECK ((num_nonnulls(long_name, citation) > 0)),
    CONSTRAINT ck_aoi_type_i18n_quality CHECK ((quality = ANY (ARRAY['human'::text, 'machine'::text, 'machine_reviewed'::text]))),
    CONSTRAINT ck_aoi_type_i18n_status CHECK ((status = ANY (ARRAY['draft'::text, 'reviewed'::text, 'published'::text])))
);


--
-- Name: aoi_type_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.aoi_type_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: aoi_type_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.aoi_type_id_seq OWNED BY public.aoi_type.id;


--
-- Name: cls_i18n; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.cls_i18n (
    cls_id integer NOT NULL,
    locale text NOT NULL,
    long_name text,
    description text,
    status text DEFAULT 'published'::text NOT NULL,
    quality text DEFAULT 'human'::text NOT NULL,
    source_checksum text NOT NULL,
    updated_by bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_cls_i18n_has_translation CHECK ((num_nonnulls(long_name, description) > 0)),
    CONSTRAINT ck_cls_i18n_quality CHECK ((quality = ANY (ARRAY['human'::text, 'machine'::text, 'machine_reviewed'::text]))),
    CONSTRAINT ck_cls_i18n_status CHECK ((status = ANY (ARRAY['draft'::text, 'reviewed'::text, 'published'::text])))
);


--
-- Name: cls_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.cls_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: cls_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.cls_id_seq OWNED BY public.cls.id;


--
-- Name: filter; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.filter (
    id bigint NOT NULL,
    url text NOT NULL,
    name text,
    create_time timestamp without time zone DEFAULT now(),
    update_time timestamp without time zone DEFAULT now()
);


--
-- Name: filter_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.filter_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: filter_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.filter_id_seq OWNED BY public.filter.id;


--
-- Name: frequency; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.frequency (
    id bigint NOT NULL,
    short_name text NOT NULL,
    long_name text
);


--
-- Name: frequency_i18n; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.frequency_i18n (
    frequency_id bigint NOT NULL,
    locale text NOT NULL,
    long_name text,
    status text DEFAULT 'published'::text NOT NULL,
    quality text DEFAULT 'human'::text NOT NULL,
    source_checksum text NOT NULL,
    updated_by bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_frequency_i18n_has_translation CHECK ((long_name IS NOT NULL)),
    CONSTRAINT ck_frequency_i18n_quality CHECK ((quality = ANY (ARRAY['human'::text, 'machine'::text, 'machine_reviewed'::text]))),
    CONSTRAINT ck_frequency_i18n_status CHECK ((status = ANY (ARRAY['draft'::text, 'reviewed'::text, 'published'::text])))
);


--
-- Name: frequency_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.frequency_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: frequency_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.frequency_id_seq OWNED BY public.frequency.id;


--
-- Name: historical_run; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.historical_run (
    id bigint NOT NULL,
    trigger bigint NOT NULL,
    cli_command text NOT NULL,
    date_start date NOT NULL,
    date_end date NOT NULL,
    geometry public.geography(MultiPolygon,4326),
    dry_run boolean NOT NULL,
    eodag_count integer,
    queued_task_count integer,
    submission_start_time timestamp with time zone NOT NULL,
    submission_end_time timestamp with time zone,
    git_hash text,
    git_tag text,
    submission_success boolean,
    submission_error text
);


--
-- Name: historical_run_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.historical_run_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: historical_run_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.historical_run_id_seq OWNED BY public.historical_run.id;


--
-- Name: hitl_request; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.hitl_request (
    id bigint NOT NULL,
    slick bigint NOT NULL,
    "user" bigint NOT NULL,
    date_requested timestamp without time zone DEFAULT now(),
    date_notified timestamp without time zone,
    escalation text
);


--
-- Name: hitl_request_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.hitl_request_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: hitl_request_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.hitl_request_id_seq OWNED BY public.hitl_request.id;


--
-- Name: hitl_slick_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.hitl_slick_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: hitl_slick_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.hitl_slick_id_seq OWNED BY public.hitl_slick.id;


--
-- Name: layer; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.layer (
    id integer NOT NULL,
    short_name text NOT NULL,
    long_name text,
    citation text,
    source_url text,
    notes text,
    start_time timestamp without time zone,
    end_time timestamp without time zone,
    "json" json,
    update_time timestamp without time zone DEFAULT now()
);


--
-- Name: layer_i18n; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.layer_i18n (
    layer_id integer NOT NULL,
    locale text NOT NULL,
    long_name text,
    notes text,
    citation text,
    status text DEFAULT 'published'::text NOT NULL,
    quality text DEFAULT 'human'::text NOT NULL,
    source_checksum text NOT NULL,
    updated_by bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_layer_i18n_has_translation CHECK ((num_nonnulls(long_name, notes, citation) > 0)),
    CONSTRAINT ck_layer_i18n_quality CHECK ((quality = ANY (ARRAY['human'::text, 'machine'::text, 'machine_reviewed'::text]))),
    CONSTRAINT ck_layer_i18n_status CHECK ((status = ANY (ARRAY['draft'::text, 'reviewed'::text, 'published'::text])))
);


--
-- Name: layer_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.layer_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: layer_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.layer_id_seq OWNED BY public.layer.id;


--
-- Name: model; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.model (
    id integer NOT NULL,
    type text NOT NULL,
    file_path text NOT NULL,
    layers text[] NOT NULL,
    cls_map json NOT NULL,
    name text,
    tile_width_m integer NOT NULL,
    tile_width_px integer NOT NULL,
    zoom_level integer GENERATED ALWAYS AS ((round(log((2)::numeric, (40075000.0 / (tile_width_m)::numeric))) - (1)::numeric)) STORED,
    scale integer GENERATED ALWAYS AS (round(((tile_width_px)::numeric / 256.0))) STORED,
    epochs integer,
    thresholds json NOT NULL,
    backbone_size integer,
    pixel_f1 double precision,
    instance_f1 double precision,
    update_time timestamp without time zone DEFAULT now() NOT NULL
);


--
-- Name: model_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.model_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: model_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.model_id_seq OWNED BY public.model.id;


--
-- Name: orchestrator_run_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.orchestrator_run_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: orchestrator_run_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.orchestrator_run_id_seq OWNED BY public.orchestrator_run.id;


--
-- Name: permission; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.permission (
    id bigint NOT NULL,
    short_name text NOT NULL,
    long_name text NOT NULL
);


--
-- Name: permission_i18n; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.permission_i18n (
    permission_id bigint NOT NULL,
    locale text NOT NULL,
    long_name text,
    status text DEFAULT 'published'::text NOT NULL,
    quality text DEFAULT 'human'::text NOT NULL,
    source_checksum text NOT NULL,
    updated_by bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_permission_i18n_has_translation CHECK ((long_name IS NOT NULL)),
    CONSTRAINT ck_permission_i18n_quality CHECK ((quality = ANY (ARRAY['human'::text, 'machine'::text, 'machine_reviewed'::text]))),
    CONSTRAINT ck_permission_i18n_status CHECK ((status = ANY (ARRAY['draft'::text, 'reviewed'::text, 'published'::text])))
);


--
-- Name: permission_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.permission_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: permission_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.permission_id_seq OWNED BY public.permission.id;


--
-- Name: source_to_tag; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.source_to_tag (
    source_ext_id text NOT NULL,
    source_type bigint NOT NULL,
    tag bigint NOT NULL,
    create_time timestamp without time zone DEFAULT now() NOT NULL
);


--
-- Name: repeat_source; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.repeat_source AS
 WITH not_oil_clses AS (
         SELECT get_slick_subclses.id
           FROM public.get_slick_subclses((1)::bigint) get_slick_subclses(id, short_name, long_name, supercls, description)
        ), agg AS (
         SELECT s.id AS source_id,
            count(DISTINCT sl.orchestrator_run) AS occurrence_count,
            (sum(sl.area) / (1000000)::double precision) AS total_area
           FROM ((((public.slick_to_source sts
             JOIN public.source s ON ((s.id = sts.source)))
             JOIN public.slick sl ON ((sl.id = sts.slick)))
             LEFT JOIN public.source_to_tag stt ON (((stt.source_ext_id = s.ext_id) AND (stt.source_type = s.type))))
             LEFT JOIN public.hitl_slick hs ON ((hs.slick = sl.id)))
          WHERE (true AND sl.active AND (NOT (sl.cls IN ( SELECT not_oil_clses.id
                   FROM not_oil_clses))) AND ((hs.cls IS NULL) OR (NOT (hs.cls IN ( SELECT not_oil_clses.id
                   FROM not_oil_clses)))) AND ((stt.tag IS NULL) OR (stt.tag <> 12)) AND sts.active AND (sts.hitl_verification IS NOT FALSE) AND (((s.type = 2) AND (sts.rank = 1)) OR ((s.type = 1) AND (sts.hitl_verification OR (sts.collated_score > (0)::double precision)) AND ((stt.tag IS NULL) OR (stt.tag <> ALL (ARRAY[5, 6, 7]))))))
          GROUP BY s.id, s.ext_id, s.type
        )
 SELECT source_id,
    occurrence_count,
    total_area,
    row_number() OVER (ORDER BY occurrence_count DESC, total_area DESC) AS global_rank
   FROM agg
  ORDER BY occurrence_count DESC, total_area DESC;


--
-- Name: sentinel1_grd_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.sentinel1_grd_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: sentinel1_grd_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.sentinel1_grd_id_seq OWNED BY public.sentinel1_grd.id;


--
-- Name: sessions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sessions (
    id bigint NOT NULL,
    "userId" bigint NOT NULL,
    "expiresAt" timestamp without time zone NOT NULL,
    token text NOT NULL,
    "createdAt" timestamp without time zone DEFAULT now(),
    "updatedAt" timestamp without time zone DEFAULT now(),
    "impersonatedBy" text,
    "ipAddress" text,
    "userAgent" text
);


--
-- Name: sessions_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.sessions_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: sessions_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.sessions_id_seq OWNED BY public.sessions.id;


--
-- Name: slick_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.slick_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: slick_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.slick_id_seq OWNED BY public.slick.id;


--
-- Name: slick_plus; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.slick_plus AS
 WITH not_oil_clses AS (
         SELECT get_slick_subclses.id
           FROM public.get_slick_subclses((1)::bigint) get_slick_subclses(id, short_name, long_name, supercls, description)
        ), base AS (
         SELECT slick.id,
            slick.slick_timestamp,
            (slick.geometry)::public.geometry AS geometry,
            slick.machine_confidence,
            slick.geometric_slick_potential AS slick_confidence,
            slick.length,
            slick.area,
            slick.perimeter,
            slick.centroid,
            slick.polsby_popper,
            slick.fill_factor,
            slick.centerlines,
            slick.aspect_ratio_factor,
            slick.cls,
            slick.orchestrator_run,
            (((slick.length ^ (2)::double precision) / slick.area) / slick.polsby_popper) AS linearity
           FROM public.slick
          WHERE (slick.active AND (NOT (slick.cls IN ( SELECT not_oil_clses.id
                   FROM not_oil_clses))))
        )
 SELECT base.id,
    base.slick_timestamp,
    base.geometry,
    base.machine_confidence,
    base.slick_confidence,
    base.length,
    base.area,
    base.perimeter,
    base.centroid,
    base.polsby_popper,
    base.fill_factor,
    base.centerlines,
    base.aspect_ratio_factor,
    base.cls,
    base.orchestrator_run,
    base.linearity,
    sentinel1_grd.scene_id AS s1_scene_id,
    sentinel1_grd.geometry AS s1_geometry,
    hs.cls AS hitl_cls,
    cls.long_name AS hitl_cls_name,
    aois.aoi_type_1_ids,
    aois.aoi_type_2_ids,
    aois.aoi_type_3_ids,
    srcs.source_type_1_ids,
    srcs.source_type_2_ids,
    srcs.source_type_3_ids,
    srcs.max_source_collated_score,
    ((('https://cerulean.skytruth.org/slicks/'::text || base.id) || '?ref=api&slick_id='::text) || base.id) AS slick_url
   FROM ((((((base
     JOIN public.orchestrator_run ON ((orchestrator_run.id = base.orchestrator_run)))
     JOIN public.sentinel1_grd ON ((sentinel1_grd.id = orchestrator_run.sentinel1_grd)))
     LEFT JOIN LATERAL ( SELECT hs_1.cls
           FROM public.hitl_slick hs_1
          WHERE (hs_1.slick = base.id)
          ORDER BY hs_1.update_time DESC
         LIMIT 1) hs ON (true))
     LEFT JOIN public.cls ON ((cls.id = hs.cls)))
     LEFT JOIN LATERAL ( SELECT array_agg(aoi.id) FILTER (WHERE (aoi.type = 1)) AS aoi_type_1_ids,
            array_agg(aoi.id) FILTER (WHERE (aoi.type = 2)) AS aoi_type_2_ids,
            array_agg(aoi.id) FILTER (WHERE (aoi.type = 3)) AS aoi_type_3_ids
           FROM (public.slick_to_aoi sta
             JOIN public.aoi ON ((aoi.id = sta.aoi)))
          WHERE (sta.slick = base.id)) aois ON (true))
     LEFT JOIN LATERAL ( SELECT array_agg(src.ext_id) FILTER (WHERE (src.type = 1)) AS source_type_1_ids,
            array_agg(src.ext_id) FILTER (WHERE (src.type = 2)) AS source_type_2_ids,
            array_agg(src.ext_id) FILTER (WHERE (src.type = 3)) AS source_type_3_ids,
            max(sts.collated_score) AS max_source_collated_score
           FROM (public.slick_to_source sts
             JOIN public.source src ON ((src.id = sts.source)))
          WHERE ((sts.slick = base.id) AND (sts.active = true))) srcs ON (true))
  WHERE ((hs.cls IS NULL) OR (NOT (hs.cls IN ( SELECT not_oil_clses.id
           FROM not_oil_clses))));


--
-- Name: slick_to_source_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.slick_to_source_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: slick_to_source_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.slick_to_source_id_seq OWNED BY public.slick_to_source.id;


--
-- Name: source_dark; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.source_dark (
    source_id bigint NOT NULL,
    geometry public.geography(Point,4326) NOT NULL,
    scene_id text,
    length_m double precision,
    detection_probability double precision
);


--
-- Name: source_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.source_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: source_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.source_id_seq OWNED BY public.source.id;


--
-- Name: source_natural; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.source_natural (
    source_id bigint NOT NULL,
    geometry public.geography(Point,4326) NOT NULL
);


--
-- Name: source_plus; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.source_plus AS
 SELECT sk.geometry,
    sts.slick AS slick_id,
    sk.machine_confidence AS slick_confidence,
    s.id AS source_id,
    s.ext_id AS mmsi_or_structure_id,
    st.short_name AS source_type,
    sts.collated_score AS source_collated_score,
    sts.rank AS source_rank,
    sts.create_time,
    sts.git_hash AS git_tag,
    ((('https://cerulean.skytruth.org/slicks/'::text || (sk.id)::text) || '?ref=api&slick_id='::text) || sk.id) AS slick_url,
        CASE
            WHEN (s.type = 1) THEN (('https://cerulean.skytruth.org/sources/'::text || s.ext_id) || '?ref=api'::text)
            WHEN (s.type = 2) THEN ((('https://cerulean.skytruth.org/?ref=api&source_score=0_Infinity&'::text || st.ext_id_name) || '='::text) || s.ext_id)
            ELSE NULL::text
        END AS source_url
   FROM (((public.slick_to_source sts
     JOIN public.source s ON ((sts.source = s.id)))
     JOIN public.slick sk ON (((sts.slick = sk.id) AND (sk.active = true))))
     JOIN public.source_type st ON ((st.id = s.type)))
  WHERE (sts.active = true)
  ORDER BY sts.slick DESC, sts.rank;


--
-- Name: source_type_i18n; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.source_type_i18n (
    source_type_id bigint NOT NULL,
    locale text NOT NULL,
    long_name text,
    citation text,
    status text DEFAULT 'published'::text NOT NULL,
    quality text DEFAULT 'human'::text NOT NULL,
    source_checksum text NOT NULL,
    updated_by bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_source_type_i18n_has_translation CHECK ((num_nonnulls(long_name, citation) > 0)),
    CONSTRAINT ck_source_type_i18n_quality CHECK ((quality = ANY (ARRAY['human'::text, 'machine'::text, 'machine_reviewed'::text]))),
    CONSTRAINT ck_source_type_i18n_status CHECK ((status = ANY (ARRAY['draft'::text, 'reviewed'::text, 'published'::text])))
);


--
-- Name: source_type_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.source_type_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: source_type_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.source_type_id_seq OWNED BY public.source_type.id;


--
-- Name: source_vessel; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.source_vessel (
    source_id bigint NOT NULL,
    ext_name text,
    ext_shiptype text,
    flag text
);


--
-- Name: subscription; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.subscription (
    id bigint NOT NULL,
    "user" bigint NOT NULL,
    filter bigint NOT NULL,
    frequency bigint NOT NULL,
    active boolean,
    create_time timestamp without time zone DEFAULT now(),
    update_time timestamp without time zone DEFAULT now()
);


--
-- Name: subscription_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.subscription_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: subscription_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.subscription_id_seq OWNED BY public.subscription.id;


--
-- Name: supported_locale; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.supported_locale (
    code text NOT NULL,
    english_name text NOT NULL,
    native_name text NOT NULL,
    text_direction text DEFAULT 'ltr'::text NOT NULL,
    fallback_code text,
    is_default boolean DEFAULT false NOT NULL,
    is_active boolean DEFAULT true NOT NULL,
    sort_order integer NOT NULL,
    notes text,
    CONSTRAINT ck_supported_locale_code_lower CHECK ((code = lower(code))),
    CONSTRAINT ck_supported_locale_default_fallback CHECK (((NOT is_default) OR (fallback_code IS NULL))),
    CONSTRAINT ck_supported_locale_direction CHECK ((text_direction = ANY (ARRAY['ltr'::text, 'rtl'::text]))),
    CONSTRAINT ck_supported_locale_fallback_self CHECK (((fallback_code IS NULL) OR (fallback_code <> code)))
);


--
-- Name: tag; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.tag (
    id bigint NOT NULL,
    short_name text NOT NULL,
    long_name text NOT NULL,
    description text,
    citation text,
    owner bigint,
    read_perm bigint,
    write_perm bigint,
    public boolean NOT NULL,
    source_profile boolean NOT NULL
);


--
-- Name: tag_i18n; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.tag_i18n (
    tag_id bigint NOT NULL,
    locale text NOT NULL,
    long_name text,
    description text,
    citation text,
    status text DEFAULT 'published'::text NOT NULL,
    quality text DEFAULT 'human'::text NOT NULL,
    source_checksum text NOT NULL,
    updated_by bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_tag_i18n_has_translation CHECK ((num_nonnulls(long_name, description, citation) > 0)),
    CONSTRAINT ck_tag_i18n_quality CHECK ((quality = ANY (ARRAY['human'::text, 'machine'::text, 'machine_reviewed'::text]))),
    CONSTRAINT ck_tag_i18n_status CHECK ((status = ANY (ARRAY['draft'::text, 'reviewed'::text, 'published'::text])))
);


--
-- Name: tag_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.tag_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: tag_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.tag_id_seq OWNED BY public.tag.id;


--
-- Name: trigger; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.trigger (
    id bigint NOT NULL,
    trigger_time timestamp without time zone DEFAULT now() NOT NULL,
    scene_count integer,
    filtered_scene_count integer,
    trigger_logs text NOT NULL,
    trigger_type character varying(200) NOT NULL
);


--
-- Name: trigger_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.trigger_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: trigger_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.trigger_id_seq OWNED BY public.trigger.id;


--
-- Name: users; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.users (
    id bigint NOT NULL,
    "firstName" text,
    "lastName" text,
    name text,
    email text NOT NULL,
    "emailVerified" boolean,
    image text,
    role text,
    organization text,
    "organizationType" jsonb,
    location text,
    "emailConsent" boolean,
    banned boolean,
    "banReason" text,
    "banExpires" timestamp without time zone,
    "createdAt" timestamp without time zone DEFAULT now(),
    "updatedAt" timestamp without time zone DEFAULT now()
);


--
-- Name: users_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.users_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: users_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.users_id_seq OWNED BY public.users.id;


--
-- Name: verifications; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.verifications (
    id bigint NOT NULL,
    identifier text NOT NULL,
    value text NOT NULL,
    "expiresAt" timestamp without time zone,
    "createdAt" timestamp without time zone DEFAULT now(),
    "updatedAt" timestamp without time zone DEFAULT now()
);


--
-- Name: verifications_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.verifications_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: verifications_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.verifications_id_seq OWNED BY public.verifications.id;


--
-- Name: accounts id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.accounts ALTER COLUMN id SET DEFAULT nextval('public.accounts_id_seq'::regclass);


--
-- Name: aoi id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi ALTER COLUMN id SET DEFAULT nextval('public.aoi_id_seq'::regclass);


--
-- Name: aoi_type id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi_type ALTER COLUMN id SET DEFAULT nextval('public.aoi_type_id_seq'::regclass);


--
-- Name: cls id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cls ALTER COLUMN id SET DEFAULT nextval('public.cls_id_seq'::regclass);


--
-- Name: filter id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.filter ALTER COLUMN id SET DEFAULT nextval('public.filter_id_seq'::regclass);


--
-- Name: frequency id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.frequency ALTER COLUMN id SET DEFAULT nextval('public.frequency_id_seq'::regclass);


--
-- Name: historical_run id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.historical_run ALTER COLUMN id SET DEFAULT nextval('public.historical_run_id_seq'::regclass);


--
-- Name: hitl_request id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.hitl_request ALTER COLUMN id SET DEFAULT nextval('public.hitl_request_id_seq'::regclass);


--
-- Name: hitl_slick id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.hitl_slick ALTER COLUMN id SET DEFAULT nextval('public.hitl_slick_id_seq'::regclass);


--
-- Name: layer id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.layer ALTER COLUMN id SET DEFAULT nextval('public.layer_id_seq'::regclass);


--
-- Name: model id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.model ALTER COLUMN id SET DEFAULT nextval('public.model_id_seq'::regclass);


--
-- Name: orchestrator_run id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.orchestrator_run ALTER COLUMN id SET DEFAULT nextval('public.orchestrator_run_id_seq'::regclass);


--
-- Name: permission id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.permission ALTER COLUMN id SET DEFAULT nextval('public.permission_id_seq'::regclass);


--
-- Name: sentinel1_grd id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sentinel1_grd ALTER COLUMN id SET DEFAULT nextval('public.sentinel1_grd_id_seq'::regclass);


--
-- Name: sessions id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sessions ALTER COLUMN id SET DEFAULT nextval('public.sessions_id_seq'::regclass);


--
-- Name: slick id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.slick ALTER COLUMN id SET DEFAULT nextval('public.slick_id_seq'::regclass);


--
-- Name: slick_to_source id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.slick_to_source ALTER COLUMN id SET DEFAULT nextval('public.slick_to_source_id_seq'::regclass);


--
-- Name: source id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.source ALTER COLUMN id SET DEFAULT nextval('public.source_id_seq'::regclass);


--
-- Name: source_type id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.source_type ALTER COLUMN id SET DEFAULT nextval('public.source_type_id_seq'::regclass);


--
-- Name: subscription id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.subscription ALTER COLUMN id SET DEFAULT nextval('public.subscription_id_seq'::regclass);


--
-- Name: tag id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.tag ALTER COLUMN id SET DEFAULT nextval('public.tag_id_seq'::regclass);


--
-- Name: trigger id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trigger ALTER COLUMN id SET DEFAULT nextval('public.trigger_id_seq'::regclass);


--
-- Name: users id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.users ALTER COLUMN id SET DEFAULT nextval('public.users_id_seq'::regclass);


--
-- Name: verifications id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.verifications ALTER COLUMN id SET DEFAULT nextval('public.verifications_id_seq'::regclass);


--
-- Name: area_identity area_identity_legacy_id_key; Type: CONSTRAINT; Schema: api_private; Owner: -
--

ALTER TABLE ONLY api_private.area_identity
    ADD CONSTRAINT area_identity_legacy_id_key UNIQUE (legacy_id);


--
-- Name: area_identity area_identity_pkey; Type: CONSTRAINT; Schema: api_private; Owner: -
--

ALTER TABLE ONLY api_private.area_identity
    ADD CONSTRAINT area_identity_pkey PRIMARY KEY (id);


--
-- Name: area_publication area_publication_pkey; Type: CONSTRAINT; Schema: api_private; Owner: -
--

ALTER TABLE ONLY api_private.area_publication
    ADD CONSTRAINT area_publication_pkey PRIMARY KEY (area_type);


--
-- Name: detection_version detection_version_pkey; Type: CONSTRAINT; Schema: api_private; Owner: -
--

ALTER TABLE ONLY api_private.detection_version
    ADD CONSTRAINT detection_version_pkey PRIMARY KEY (slick_id);


--
-- Name: accounts accounts_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.accounts
    ADD CONSTRAINT accounts_pkey PRIMARY KEY (id);


--
-- Name: alembic_version alembic_version_pkc; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.alembic_version
    ADD CONSTRAINT alembic_version_pkc PRIMARY KEY (version_num);


--
-- Name: aoi_eez aoi_eez_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi_eez
    ADD CONSTRAINT aoi_eez_pkey PRIMARY KEY (aoi_id);


--
-- Name: aoi_i18n aoi_i18n_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi_i18n
    ADD CONSTRAINT aoi_i18n_pkey PRIMARY KEY (aoi_id, locale);


--
-- Name: aoi_iho aoi_iho_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi_iho
    ADD CONSTRAINT aoi_iho_pkey PRIMARY KEY (aoi_id);


--
-- Name: aoi_mpa aoi_mpa_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi_mpa
    ADD CONSTRAINT aoi_mpa_pkey PRIMARY KEY (aoi_id);


--
-- Name: aoi aoi_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi
    ADD CONSTRAINT aoi_pkey PRIMARY KEY (id);


--
-- Name: aoi_type_i18n aoi_type_i18n_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi_type_i18n
    ADD CONSTRAINT aoi_type_i18n_pkey PRIMARY KEY (aoi_type_id, locale);


--
-- Name: aoi_type aoi_type_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi_type
    ADD CONSTRAINT aoi_type_pkey PRIMARY KEY (id);


--
-- Name: aoi_user aoi_user_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi_user
    ADD CONSTRAINT aoi_user_pkey PRIMARY KEY (aoi_id);


--
-- Name: cls_i18n cls_i18n_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cls_i18n
    ADD CONSTRAINT cls_i18n_pkey PRIMARY KEY (cls_id, locale);


--
-- Name: cls cls_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cls
    ADD CONSTRAINT cls_pkey PRIMARY KEY (id);


--
-- Name: cls cls_short_name_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cls
    ADD CONSTRAINT cls_short_name_key UNIQUE (short_name);


--
-- Name: filter filter_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.filter
    ADD CONSTRAINT filter_pkey PRIMARY KEY (id);


--
-- Name: frequency_i18n frequency_i18n_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.frequency_i18n
    ADD CONSTRAINT frequency_i18n_pkey PRIMARY KEY (frequency_id, locale);


--
-- Name: frequency frequency_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.frequency
    ADD CONSTRAINT frequency_pkey PRIMARY KEY (id);


--
-- Name: frequency frequency_short_name_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.frequency
    ADD CONSTRAINT frequency_short_name_key UNIQUE (short_name);


--
-- Name: historical_run historical_run_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.historical_run
    ADD CONSTRAINT historical_run_pkey PRIMARY KEY (id);


--
-- Name: hitl_request hitl_request_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.hitl_request
    ADD CONSTRAINT hitl_request_pkey PRIMARY KEY (id);


--
-- Name: hitl_slick hitl_slick_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.hitl_slick
    ADD CONSTRAINT hitl_slick_pkey PRIMARY KEY (id);


--
-- Name: layer_i18n layer_i18n_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.layer_i18n
    ADD CONSTRAINT layer_i18n_pkey PRIMARY KEY (layer_id, locale);


--
-- Name: layer layer_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.layer
    ADD CONSTRAINT layer_pkey PRIMARY KEY (id);


--
-- Name: layer layer_short_name_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.layer
    ADD CONSTRAINT layer_short_name_key UNIQUE (short_name);


--
-- Name: model model_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.model
    ADD CONSTRAINT model_pkey PRIMARY KEY (id);


--
-- Name: orchestrator_run orchestrator_run_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.orchestrator_run
    ADD CONSTRAINT orchestrator_run_pkey PRIMARY KEY (id);


--
-- Name: permission_i18n permission_i18n_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.permission_i18n
    ADD CONSTRAINT permission_i18n_pkey PRIMARY KEY (permission_id, locale);


--
-- Name: permission permission_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.permission
    ADD CONSTRAINT permission_pkey PRIMARY KEY (id);


--
-- Name: permission permission_short_name_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.permission
    ADD CONSTRAINT permission_short_name_key UNIQUE (short_name);


--
-- Name: sentinel1_grd sentinel1_grd_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sentinel1_grd
    ADD CONSTRAINT sentinel1_grd_pkey PRIMARY KEY (id);


--
-- Name: sentinel1_grd sentinel1_grd_scene_id_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sentinel1_grd
    ADD CONSTRAINT sentinel1_grd_scene_id_key UNIQUE (scene_id);


--
-- Name: sessions sessions_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sessions
    ADD CONSTRAINT sessions_pkey PRIMARY KEY (id);


--
-- Name: slick slick_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.slick
    ADD CONSTRAINT slick_pkey PRIMARY KEY (id);


--
-- Name: slick_to_aoi slick_to_aoi_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.slick_to_aoi
    ADD CONSTRAINT slick_to_aoi_pkey PRIMARY KEY (slick, aoi);


--
-- Name: slick_to_source slick_to_source_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.slick_to_source
    ADD CONSTRAINT slick_to_source_pkey PRIMARY KEY (id);


--
-- Name: source_dark source_dark_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.source_dark
    ADD CONSTRAINT source_dark_pkey PRIMARY KEY (source_id);


--
-- Name: source_infra source_infra_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.source_infra
    ADD CONSTRAINT source_infra_pkey PRIMARY KEY (source_id);


--
-- Name: source_natural source_natural_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.source_natural
    ADD CONSTRAINT source_natural_pkey PRIMARY KEY (source_id);


--
-- Name: source source_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.source
    ADD CONSTRAINT source_pkey PRIMARY KEY (id);


--
-- Name: source_to_tag source_to_tag_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.source_to_tag
    ADD CONSTRAINT source_to_tag_pkey PRIMARY KEY (source_ext_id, source_type, tag);


--
-- Name: source_type_i18n source_type_i18n_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.source_type_i18n
    ADD CONSTRAINT source_type_i18n_pkey PRIMARY KEY (source_type_id, locale);


--
-- Name: source_type source_type_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.source_type
    ADD CONSTRAINT source_type_pkey PRIMARY KEY (id);


--
-- Name: source_vessel source_vessel_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.source_vessel
    ADD CONSTRAINT source_vessel_pkey PRIMARY KEY (source_id);


--
-- Name: subscription subscription_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.subscription
    ADD CONSTRAINT subscription_pkey PRIMARY KEY (id);


--
-- Name: supported_locale supported_locale_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.supported_locale
    ADD CONSTRAINT supported_locale_pkey PRIMARY KEY (code);


--
-- Name: tag_i18n tag_i18n_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.tag_i18n
    ADD CONSTRAINT tag_i18n_pkey PRIMARY KEY (tag_id, locale);


--
-- Name: tag tag_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.tag
    ADD CONSTRAINT tag_pkey PRIMARY KEY (id);


--
-- Name: tag tag_short_name_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.tag
    ADD CONSTRAINT tag_short_name_key UNIQUE (short_name);


--
-- Name: trigger trigger_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trigger
    ADD CONSTRAINT trigger_pkey PRIMARY KEY (id);


--
-- Name: hitl_request uq_hitl_request_slick_user; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.hitl_request
    ADD CONSTRAINT uq_hitl_request_slick_user UNIQUE (slick, "user");


--
-- Name: slick_to_source uq_slick_to_source_slick_source; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.slick_to_source
    ADD CONSTRAINT uq_slick_to_source_slick_source UNIQUE (slick, source);


--
-- Name: source uq_source_extid_type; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.source
    ADD CONSTRAINT uq_source_extid_type UNIQUE (ext_id, type);


--
-- Name: users users_email_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.users
    ADD CONSTRAINT users_email_key UNIQUE (email);


--
-- Name: users users_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.users
    ADD CONSTRAINT users_pkey PRIMARY KEY (id);


--
-- Name: verifications verifications_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.verifications
    ADD CONSTRAINT verifications_pkey PRIMARY KEY (id);


--
-- Name: idx_api_detection_updated; Type: INDEX; Schema: api_private; Owner: -
--

CREATE INDEX idx_api_detection_updated ON api_private.detection_version USING btree (updated_at, slick_id);


--
-- Name: idx_aoi_chunks_geometry; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_aoi_chunks_geometry ON public.aoi_chunks USING gist (geometry);


--
-- Name: idx_aoi_geometry; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_aoi_geometry ON public.aoi USING gist (geometry);


--
-- Name: idx_aoi_i18n_locale_published; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_aoi_i18n_locale_published ON public.aoi_i18n USING btree (locale) WHERE (status = 'published'::text);


--
-- Name: idx_aoi_type_i18n_locale_published; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_aoi_type_i18n_locale_published ON public.aoi_type_i18n USING btree (locale) WHERE (status = 'published'::text);


--
-- Name: idx_api_raw_time; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_api_raw_time ON public.slick USING btree (slick_timestamp, id);


--
-- Name: idx_api_review; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_api_review ON public.hitl_slick USING btree (slick, update_time DESC, id DESC);


--
-- Name: idx_api_scene_geom; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_api_scene_geom ON public.sentinel1_grd USING gist ((
CASE
    WHEN ((public.st_xmax(((geometry)::public.geometry)::public.box3d) - public.st_xmin(((geometry)::public.geometry)::public.box3d)) > (180)::double precision) THEN public.st_wrapx(public.st_shiftlongitude((geometry)::public.geometry), (180)::double precision, ('-360'::integer)::double precision)
    ELSE (geometry)::public.geometry
END));


--
-- Name: idx_api_scene_time; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_api_scene_time ON public.sentinel1_grd USING btree ((start_time AT TIME ZONE 'UTC'::text), id);


--
-- Name: idx_api_score; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_api_score ON public.slick_to_source USING btree (slick, collated_score DESC) WHERE (active AND (hitl_verification IS NOT FALSE) AND (collated_score IS NOT NULL));


--
-- Name: idx_api_source_type; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX idx_api_source_type ON public.source_type USING btree (short_name) WHERE (short_name = ANY (ARRAY['VESSEL'::text, 'INFRA'::text, 'NATURAL'::text]));


--
-- Name: idx_api_time; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_api_time ON public.slick USING btree (slick_timestamp, id) WHERE active;


--
-- Name: idx_cls_i18n_locale_published; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_cls_i18n_locale_published ON public.cls_i18n USING btree (locale) WHERE (status = 'published'::text);


--
-- Name: idx_frequency_i18n_locale_published; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_frequency_i18n_locale_published ON public.frequency_i18n USING btree (locale) WHERE (status = 'published'::text);


--
-- Name: idx_historical_run_geometry; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_historical_run_geometry ON public.historical_run USING gist (geometry);


--
-- Name: idx_layer_i18n_locale_published; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_layer_i18n_locale_published ON public.layer_i18n USING btree (locale) WHERE (status = 'published'::text);


--
-- Name: idx_layer_short_name; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_layer_short_name ON public.layer USING btree (short_name);


--
-- Name: idx_model_file_path; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_model_file_path ON public.model USING btree (file_path);


--
-- Name: idx_model_name; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_model_name ON public.model USING btree (name);


--
-- Name: idx_orchestrator_run_geometry; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_orchestrator_run_geometry ON public.orchestrator_run USING gist (geometry);


--
-- Name: idx_orchestrator_run_git_hash; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_orchestrator_run_git_hash ON public.orchestrator_run USING btree (git_hash);


--
-- Name: idx_orchestrator_run_git_tag; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_orchestrator_run_git_tag ON public.orchestrator_run USING btree (git_tag);


--
-- Name: idx_orchestrator_run_sentinel1_grd; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_orchestrator_run_sentinel1_grd ON public.orchestrator_run USING btree (sentinel1_grd);


--
-- Name: idx_orchestrator_run_time; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_orchestrator_run_time ON public.orchestrator_run USING btree (inference_start_time, inference_end_time);


--
-- Name: idx_permission_i18n_locale_published; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_permission_i18n_locale_published ON public.permission_i18n USING btree (locale) WHERE (status = 'published'::text);


--
-- Name: idx_sentinel1_grd_geometry; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_sentinel1_grd_geometry ON public.sentinel1_grd USING gist (geometry);


--
-- Name: idx_sentinel1_grd_scene_id; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX idx_sentinel1_grd_scene_id ON public.sentinel1_grd USING btree (scene_id);


--
-- Name: idx_slick_centroid; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_slick_centroid ON public.slick USING gist (centroid);


--
-- Name: idx_slick_centroid_3857; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_slick_centroid_3857 ON public.slick USING gist (centroid_3857);


--
-- Name: idx_slick_cls; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_slick_cls ON public.slick USING btree (cls);


--
-- Name: idx_slick_confidence; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_slick_confidence ON public.slick USING btree (machine_confidence);


--
-- Name: idx_slick_fill_factor; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_slick_fill_factor ON public.slick USING btree (fill_factor);


--
-- Name: idx_slick_geom; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_slick_geom ON public.slick USING gist (((geometry)::public.geometry));


--
-- Name: idx_slick_geom_3857; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_slick_geom_3857 ON public.slick USING gist (geom_3857);


--
-- Name: idx_slick_geom_3857_simplified; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_slick_geom_3857_simplified ON public.slick USING gist (geom_3857_simplified);


--
-- Name: idx_slick_geometric_slick_potential; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_slick_geometric_slick_potential ON public.slick USING btree (geometric_slick_potential);


--
-- Name: idx_slick_geometry; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_slick_geometry ON public.slick USING gist (geometry);


--
-- Name: idx_slick_hitl; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_slick_hitl ON public.slick USING btree (hitl_cls);


--
-- Name: idx_slick_length; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_slick_length ON public.slick USING btree (length);


--
-- Name: idx_slick_orchestrator_run; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_slick_orchestrator_run ON public.slick USING btree (orchestrator_run);


--
-- Name: idx_slick_polsby_popper; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_slick_polsby_popper ON public.slick USING btree (polsby_popper);


--
-- Name: idx_slick_to_aoi_aoi; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_slick_to_aoi_aoi ON public.slick_to_aoi USING btree (aoi);


--
-- Name: idx_slick_to_aoi_slick; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_slick_to_aoi_slick ON public.slick_to_aoi USING btree (slick);


--
-- Name: idx_slick_to_source_collated_score; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_slick_to_source_collated_score ON public.slick_to_source USING btree (collated_score);


--
-- Name: idx_slick_to_source_geometry; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_slick_to_source_geometry ON public.slick_to_source USING gist (geometry);


--
-- Name: idx_slick_to_source_source; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_slick_to_source_source ON public.slick_to_source USING btree (source);


--
-- Name: idx_source_dark_geometry; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_source_dark_geometry ON public.source_dark USING gist (geometry);


--
-- Name: idx_source_ext_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_source_ext_id ON public.source USING btree (ext_id);


--
-- Name: idx_source_ext_id_first_three_chars; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_source_ext_id_first_three_chars ON public.source USING btree ("left"(ext_id, 3));


--
-- Name: idx_source_ext_id_type; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_source_ext_id_type ON public.source USING btree (ext_id, type);


--
-- Name: idx_source_infra_geometry; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_source_infra_geometry ON public.source_infra USING gist (geometry);


--
-- Name: idx_source_natural_geometry; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_source_natural_geometry ON public.source_natural USING gist (geometry);


--
-- Name: idx_source_to_tag_source_ext_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_source_to_tag_source_ext_id ON public.source_to_tag USING btree (source_ext_id);


--
-- Name: idx_source_to_tag_source_pair; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_source_to_tag_source_pair ON public.source_to_tag USING btree (source_ext_id, source_type);


--
-- Name: idx_source_to_tag_source_type; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_source_to_tag_source_type ON public.source_to_tag USING btree (source_type);


--
-- Name: idx_source_to_tag_tag; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_source_to_tag_tag ON public.source_to_tag USING btree (tag);


--
-- Name: idx_source_type_i18n_locale_published; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_source_type_i18n_locale_published ON public.source_type_i18n USING btree (locale) WHERE (status = 'published'::text);


--
-- Name: idx_tag_i18n_locale_published; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_tag_i18n_locale_published ON public.tag_i18n USING btree (locale) WHERE (status = 'published'::text);


--
-- Name: idx_trigger_trigger_time; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_trigger_trigger_time ON public.trigger USING btree (trigger_time);


--
-- Name: uq_supported_locale_single_default; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_supported_locale_single_default ON public.supported_locale USING btree (is_default) WHERE is_default;


--
-- Name: uq_supported_locale_sort_order; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_supported_locale_sort_order ON public.supported_locale USING btree (sort_order);


--
-- Name: hitl_slick api_detection_version; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER api_detection_version AFTER INSERT OR DELETE OR UPDATE ON public.hitl_slick FOR EACH ROW EXECUTE FUNCTION api_private.touch_detection();


--
-- Name: orchestrator_run api_detection_version; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER api_detection_version AFTER UPDATE OF git_tag, sentinel1_grd, sea_ice_date, asa_vessel_time, asa_infra_time ON public.orchestrator_run FOR EACH ROW EXECUTE FUNCTION api_private.touch_detection();


--
-- Name: sentinel1_grd api_detection_version; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER api_detection_version AFTER UPDATE OF scene_id ON public.sentinel1_grd FOR EACH ROW EXECUTE FUNCTION api_private.touch_detection();


--
-- Name: slick api_detection_version; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER api_detection_version AFTER INSERT OR UPDATE OF slick_timestamp, geometry, active, orchestrator_run, create_time, cls, precursor_slicks, area, length, perimeter, polsby_popper, fill_factor, aspect_ratio_factor, geometric_slick_potential ON public.slick FOR EACH ROW EXECUTE FUNCTION api_private.touch_detection();


--
-- Name: slick_to_source api_detection_version; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER api_detection_version AFTER INSERT OR DELETE OR UPDATE OF slick, source, active, collated_score, hitl_verification, rank, hitl_time, hitl_confidence, create_time, git_hash, git_tag ON public.slick_to_source FOR EACH ROW EXECUTE FUNCTION api_private.touch_detection();


--
-- Name: source api_detection_version; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER api_detection_version AFTER UPDATE OF type, ext_id ON public.source FOR EACH ROW EXECUTE FUNCTION api_private.touch_detection();


--
-- Name: slick slick_before_trigger; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER slick_before_trigger BEFORE INSERT ON public.slick FOR EACH ROW EXECUTE FUNCTION public.slick_before_trigger_func();


--
-- Name: slick_to_source slick_to_source_apply_exc_state; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER slick_to_source_apply_exc_state BEFORE INSERT OR UPDATE OF source, active ON public.slick_to_source FOR EACH ROW EXECUTE FUNCTION public.apply_exc_state_to_slick_to_source();


--
-- Name: source_to_tag source_to_tag_sync_exc_state_delete; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER source_to_tag_sync_exc_state_delete AFTER DELETE ON public.source_to_tag FOR EACH ROW EXECUTE FUNCTION public.sync_exc_tag_to_slick_to_source();


--
-- Name: source_to_tag source_to_tag_sync_exc_state_write; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER source_to_tag_sync_exc_state_write AFTER INSERT OR UPDATE OF source_ext_id, source_type, tag ON public.source_to_tag FOR EACH ROW EXECUTE FUNCTION public.sync_exc_tag_to_slick_to_source();


--
-- Name: area_identity area_identity_legacy_id_fkey; Type: FK CONSTRAINT; Schema: api_private; Owner: -
--

ALTER TABLE ONLY api_private.area_identity
    ADD CONSTRAINT area_identity_legacy_id_fkey FOREIGN KEY (legacy_id) REFERENCES public.aoi(id) ON DELETE SET NULL;


--
-- Name: detection_version detection_version_slick_id_fkey; Type: FK CONSTRAINT; Schema: api_private; Owner: -
--

ALTER TABLE ONLY api_private.detection_version
    ADD CONSTRAINT detection_version_slick_id_fkey FOREIGN KEY (slick_id) REFERENCES public.slick(id) ON DELETE CASCADE;


--
-- Name: accounts accounts_userId_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.accounts
    ADD CONSTRAINT "accounts_userId_fkey" FOREIGN KEY ("userId") REFERENCES public.users(id);


--
-- Name: aoi_chunks aoi_chunks_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi_chunks
    ADD CONSTRAINT aoi_chunks_id_fkey FOREIGN KEY (id) REFERENCES public.aoi(id) ON DELETE CASCADE DEFERRABLE INITIALLY DEFERRED;


--
-- Name: aoi_eez aoi_eez_aoi_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi_eez
    ADD CONSTRAINT aoi_eez_aoi_id_fkey FOREIGN KEY (aoi_id) REFERENCES public.aoi(id);


--
-- Name: aoi_i18n aoi_i18n_aoi_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi_i18n
    ADD CONSTRAINT aoi_i18n_aoi_id_fkey FOREIGN KEY (aoi_id) REFERENCES public.aoi(id) ON DELETE CASCADE;


--
-- Name: aoi_i18n aoi_i18n_locale_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi_i18n
    ADD CONSTRAINT aoi_i18n_locale_fkey FOREIGN KEY (locale) REFERENCES public.supported_locale(code);


--
-- Name: aoi_i18n aoi_i18n_updated_by_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi_i18n
    ADD CONSTRAINT aoi_i18n_updated_by_fkey FOREIGN KEY (updated_by) REFERENCES public.users(id) ON DELETE SET NULL;


--
-- Name: aoi_iho aoi_iho_aoi_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi_iho
    ADD CONSTRAINT aoi_iho_aoi_id_fkey FOREIGN KEY (aoi_id) REFERENCES public.aoi(id);


--
-- Name: aoi_mpa aoi_mpa_aoi_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi_mpa
    ADD CONSTRAINT aoi_mpa_aoi_id_fkey FOREIGN KEY (aoi_id) REFERENCES public.aoi(id);


--
-- Name: aoi aoi_type_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi
    ADD CONSTRAINT aoi_type_fkey FOREIGN KEY (type) REFERENCES public.aoi_type(id);


--
-- Name: aoi_type_i18n aoi_type_i18n_aoi_type_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi_type_i18n
    ADD CONSTRAINT aoi_type_i18n_aoi_type_id_fkey FOREIGN KEY (aoi_type_id) REFERENCES public.aoi_type(id) ON DELETE CASCADE;


--
-- Name: aoi_type_i18n aoi_type_i18n_locale_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi_type_i18n
    ADD CONSTRAINT aoi_type_i18n_locale_fkey FOREIGN KEY (locale) REFERENCES public.supported_locale(code);


--
-- Name: aoi_type_i18n aoi_type_i18n_updated_by_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi_type_i18n
    ADD CONSTRAINT aoi_type_i18n_updated_by_fkey FOREIGN KEY (updated_by) REFERENCES public.users(id) ON DELETE SET NULL;


--
-- Name: aoi_user aoi_user_aoi_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi_user
    ADD CONSTRAINT aoi_user_aoi_id_fkey FOREIGN KEY (aoi_id) REFERENCES public.aoi(id);


--
-- Name: aoi_user aoi_user_user_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.aoi_user
    ADD CONSTRAINT aoi_user_user_fkey FOREIGN KEY ("user") REFERENCES public.users(id);


--
-- Name: cls_i18n cls_i18n_cls_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cls_i18n
    ADD CONSTRAINT cls_i18n_cls_id_fkey FOREIGN KEY (cls_id) REFERENCES public.cls(id) ON DELETE CASCADE;


--
-- Name: cls_i18n cls_i18n_locale_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cls_i18n
    ADD CONSTRAINT cls_i18n_locale_fkey FOREIGN KEY (locale) REFERENCES public.supported_locale(code);


--
-- Name: cls_i18n cls_i18n_updated_by_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cls_i18n
    ADD CONSTRAINT cls_i18n_updated_by_fkey FOREIGN KEY (updated_by) REFERENCES public.users(id) ON DELETE SET NULL;


--
-- Name: cls cls_supercls_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.cls
    ADD CONSTRAINT cls_supercls_fkey FOREIGN KEY (supercls) REFERENCES public.cls(id);


--
-- Name: frequency_i18n frequency_i18n_frequency_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.frequency_i18n
    ADD CONSTRAINT frequency_i18n_frequency_id_fkey FOREIGN KEY (frequency_id) REFERENCES public.frequency(id) ON DELETE CASCADE;


--
-- Name: frequency_i18n frequency_i18n_locale_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.frequency_i18n
    ADD CONSTRAINT frequency_i18n_locale_fkey FOREIGN KEY (locale) REFERENCES public.supported_locale(code);


--
-- Name: frequency_i18n frequency_i18n_updated_by_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.frequency_i18n
    ADD CONSTRAINT frequency_i18n_updated_by_fkey FOREIGN KEY (updated_by) REFERENCES public.users(id) ON DELETE SET NULL;


--
-- Name: historical_run historical_run_trigger_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.historical_run
    ADD CONSTRAINT historical_run_trigger_fkey FOREIGN KEY (trigger) REFERENCES public.trigger(id);


--
-- Name: hitl_request hitl_request_slick_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.hitl_request
    ADD CONSTRAINT hitl_request_slick_fkey FOREIGN KEY (slick) REFERENCES public.slick(id);


--
-- Name: hitl_request hitl_request_user_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.hitl_request
    ADD CONSTRAINT hitl_request_user_fkey FOREIGN KEY ("user") REFERENCES public.users(id);


--
-- Name: hitl_slick hitl_slick_cls_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.hitl_slick
    ADD CONSTRAINT hitl_slick_cls_fkey FOREIGN KEY (cls) REFERENCES public.cls(id);


--
-- Name: hitl_slick hitl_slick_slick_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.hitl_slick
    ADD CONSTRAINT hitl_slick_slick_fkey FOREIGN KEY (slick) REFERENCES public.slick(id);


--
-- Name: hitl_slick hitl_slick_user_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.hitl_slick
    ADD CONSTRAINT hitl_slick_user_fkey FOREIGN KEY ("user") REFERENCES public.users(id);


--
-- Name: layer_i18n layer_i18n_layer_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.layer_i18n
    ADD CONSTRAINT layer_i18n_layer_id_fkey FOREIGN KEY (layer_id) REFERENCES public.layer(id) ON DELETE CASCADE;


--
-- Name: layer_i18n layer_i18n_locale_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.layer_i18n
    ADD CONSTRAINT layer_i18n_locale_fkey FOREIGN KEY (locale) REFERENCES public.supported_locale(code);


--
-- Name: layer_i18n layer_i18n_updated_by_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.layer_i18n
    ADD CONSTRAINT layer_i18n_updated_by_fkey FOREIGN KEY (updated_by) REFERENCES public.users(id) ON DELETE SET NULL;


--
-- Name: orchestrator_run orchestrator_run_model_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.orchestrator_run
    ADD CONSTRAINT orchestrator_run_model_fkey FOREIGN KEY (model) REFERENCES public.model(id);


--
-- Name: orchestrator_run orchestrator_run_sentinel1_grd_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.orchestrator_run
    ADD CONSTRAINT orchestrator_run_sentinel1_grd_fkey FOREIGN KEY (sentinel1_grd) REFERENCES public.sentinel1_grd(id);


--
-- Name: orchestrator_run orchestrator_run_trigger_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.orchestrator_run
    ADD CONSTRAINT orchestrator_run_trigger_fkey FOREIGN KEY (trigger) REFERENCES public.trigger(id);


--
-- Name: permission_i18n permission_i18n_locale_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.permission_i18n
    ADD CONSTRAINT permission_i18n_locale_fkey FOREIGN KEY (locale) REFERENCES public.supported_locale(code);


--
-- Name: permission_i18n permission_i18n_permission_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.permission_i18n
    ADD CONSTRAINT permission_i18n_permission_id_fkey FOREIGN KEY (permission_id) REFERENCES public.permission(id) ON DELETE CASCADE;


--
-- Name: permission_i18n permission_i18n_updated_by_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.permission_i18n
    ADD CONSTRAINT permission_i18n_updated_by_fkey FOREIGN KEY (updated_by) REFERENCES public.users(id) ON DELETE SET NULL;


--
-- Name: sessions sessions_userId_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sessions
    ADD CONSTRAINT "sessions_userId_fkey" FOREIGN KEY ("userId") REFERENCES public.users(id);


--
-- Name: slick slick_hitl_cls_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.slick
    ADD CONSTRAINT slick_hitl_cls_fkey FOREIGN KEY (hitl_cls) REFERENCES public.cls(id);


--
-- Name: slick slick_orchestrator_run_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.slick
    ADD CONSTRAINT slick_orchestrator_run_fkey FOREIGN KEY (orchestrator_run) REFERENCES public.orchestrator_run(id);


--
-- Name: slick_to_aoi slick_to_aoi_aoi_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.slick_to_aoi
    ADD CONSTRAINT slick_to_aoi_aoi_fkey FOREIGN KEY (aoi) REFERENCES public.aoi(id) ON DELETE CASCADE DEFERRABLE INITIALLY DEFERRED;


--
-- Name: slick_to_aoi slick_to_aoi_slick_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.slick_to_aoi
    ADD CONSTRAINT slick_to_aoi_slick_fkey FOREIGN KEY (slick) REFERENCES public.slick(id) ON DELETE CASCADE DEFERRABLE INITIALLY DEFERRED;


--
-- Name: slick_to_source slick_to_source_hitl_user_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.slick_to_source
    ADD CONSTRAINT slick_to_source_hitl_user_fkey FOREIGN KEY (hitl_user) REFERENCES public.users(id);


--
-- Name: slick_to_source slick_to_source_slick_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.slick_to_source
    ADD CONSTRAINT slick_to_source_slick_fkey FOREIGN KEY (slick) REFERENCES public.slick(id);


--
-- Name: slick_to_source slick_to_source_source_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.slick_to_source
    ADD CONSTRAINT slick_to_source_source_fkey FOREIGN KEY (source) REFERENCES public.source(id);


--
-- Name: source_dark source_dark_source_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.source_dark
    ADD CONSTRAINT source_dark_source_id_fkey FOREIGN KEY (source_id) REFERENCES public.source(id);


--
-- Name: source_infra source_infra_source_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.source_infra
    ADD CONSTRAINT source_infra_source_id_fkey FOREIGN KEY (source_id) REFERENCES public.source(id);


--
-- Name: source_natural source_natural_source_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.source_natural
    ADD CONSTRAINT source_natural_source_id_fkey FOREIGN KEY (source_id) REFERENCES public.source(id);


--
-- Name: source_to_tag source_to_tag_tag_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.source_to_tag
    ADD CONSTRAINT source_to_tag_tag_fkey FOREIGN KEY (tag) REFERENCES public.tag(id);


--
-- Name: source source_type_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.source
    ADD CONSTRAINT source_type_fkey FOREIGN KEY (type) REFERENCES public.source_type(id);


--
-- Name: source_type_i18n source_type_i18n_locale_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.source_type_i18n
    ADD CONSTRAINT source_type_i18n_locale_fkey FOREIGN KEY (locale) REFERENCES public.supported_locale(code);


--
-- Name: source_type_i18n source_type_i18n_source_type_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.source_type_i18n
    ADD CONSTRAINT source_type_i18n_source_type_id_fkey FOREIGN KEY (source_type_id) REFERENCES public.source_type(id) ON DELETE CASCADE;


--
-- Name: source_type_i18n source_type_i18n_updated_by_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.source_type_i18n
    ADD CONSTRAINT source_type_i18n_updated_by_fkey FOREIGN KEY (updated_by) REFERENCES public.users(id) ON DELETE SET NULL;


--
-- Name: source_vessel source_vessel_source_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.source_vessel
    ADD CONSTRAINT source_vessel_source_id_fkey FOREIGN KEY (source_id) REFERENCES public.source(id);


--
-- Name: subscription subscription_filter_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.subscription
    ADD CONSTRAINT subscription_filter_fkey FOREIGN KEY (filter) REFERENCES public.filter(id);


--
-- Name: subscription subscription_frequency_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.subscription
    ADD CONSTRAINT subscription_frequency_fkey FOREIGN KEY (frequency) REFERENCES public.frequency(id);


--
-- Name: subscription subscription_user_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.subscription
    ADD CONSTRAINT subscription_user_fkey FOREIGN KEY ("user") REFERENCES public.users(id);


--
-- Name: supported_locale supported_locale_fallback_code_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.supported_locale
    ADD CONSTRAINT supported_locale_fallback_code_fkey FOREIGN KEY (fallback_code) REFERENCES public.supported_locale(code);


--
-- Name: tag_i18n tag_i18n_locale_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.tag_i18n
    ADD CONSTRAINT tag_i18n_locale_fkey FOREIGN KEY (locale) REFERENCES public.supported_locale(code);


--
-- Name: tag_i18n tag_i18n_tag_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.tag_i18n
    ADD CONSTRAINT tag_i18n_tag_id_fkey FOREIGN KEY (tag_id) REFERENCES public.tag(id) ON DELETE CASCADE;


--
-- Name: tag_i18n tag_i18n_updated_by_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.tag_i18n
    ADD CONSTRAINT tag_i18n_updated_by_fkey FOREIGN KEY (updated_by) REFERENCES public.users(id) ON DELETE SET NULL;


--
-- Name: tag tag_owner_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.tag
    ADD CONSTRAINT tag_owner_fkey FOREIGN KEY (owner) REFERENCES public.users(id);


--
-- Name: tag tag_read_perm_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.tag
    ADD CONSTRAINT tag_read_perm_fkey FOREIGN KEY (read_perm) REFERENCES public.permission(id);


--
-- Name: tag tag_write_perm_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.tag
    ADD CONSTRAINT tag_write_perm_fkey FOREIGN KEY (write_perm) REFERENCES public.permission(id);


--
-- PostgreSQL database dump complete
--
