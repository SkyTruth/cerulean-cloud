"""Add shared source geometry while preserving the inline ASA payloads.

Revision ID: f4b29a603d81
Revises: 9c73b5c1d2e4
"""

from alembic import op

revision = "f4b29a603d81"
down_revision = "9c73b5c1d2e4"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE public.source_geom (
            id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            source_id bigint NOT NULL REFERENCES public.source(id),
            scene_id bigint NOT NULL REFERENCES public.sentinel1_grd(id),
            fingerprint bytea NOT NULL,
            geometry geography(Geometry,4326) NOT NULL,
            display_points geometry(MultiPoint,4326),
            display_times timestamp[],
            extrapolated bit varying,
            ssvid jsonb,
            feature_ids text[],  -- only needed when IDs differ from the displayed time
            original_fc jsonb,
            UNIQUE (source_id, scene_id, fingerprint),
            UNIQUE (id, source_id),
            CONSTRAINT source_geom_payload CHECK (
                (original_fc IS NOT NULL AND num_nonnulls(display_points, display_times, extrapolated, ssvid, feature_ids) = 0)
                OR (original_fc IS NULL AND GeometryType(geometry::geometry) = 'POINT'
                    AND num_nonnulls(display_points, display_times, extrapolated, ssvid, feature_ids) = 0)
                OR (original_fc IS NULL AND GeometryType(geometry::geometry) = 'LINESTRING' AND display_times IS NOT NULL AND extrapolated IS NOT NULL
                    AND ssvid IS NOT NULL AND cardinality(display_times) = length(extrapolated)
                    AND (feature_ids IS NULL OR cardinality(feature_ids) = cardinality(display_times)))
            )
        );

        ALTER TABLE public.slick_to_source ADD COLUMN source_geom_id bigint;
        ALTER TABLE public.slick_to_source ADD CONSTRAINT slick_to_source_geom_fkey
            FOREIGN KEY (source_geom_id, source) REFERENCES public.source_geom(id, source_id) NOT VALID;
        """
    )
    op.execute(
        """
        CREATE FUNCTION public.source_geom_geojson(t public.source_geom) RETURNS jsonb
        LANGUAGE sql STABLE STRICT SET extra_float_digits = 3 AS $$
            SELECT CASE WHEN t.original_fc IS NOT NULL THEN t.original_fc
            WHEN t.display_times IS NULL AND GeometryType(t.geometry::geometry) = 'POINT' THEN
                jsonb_build_object('type', 'FeatureCollection', 'features', jsonb_build_array(
                    jsonb_build_object('id', '0', 'type', 'Feature', 'properties', '{}'::jsonb,
                        'geometry', jsonb_build_object('type', 'Point', 'coordinates',
                            jsonb_build_array(ST_X(t.geometry::geometry), ST_Y(t.geometry::geometry))))))
            ELSE (
                SELECT jsonb_build_object('type', 'FeatureCollection', 'features',
                    jsonb_agg(jsonb_build_object(
                        'type', 'Feature', 'id', coalesce(t.feature_ids[i], stamp),
                        'geometry', jsonb_build_object('type', 'Point',
                            'coordinates', jsonb_build_array(ST_X(p.geom), ST_Y(p.geom))),
                        'properties', jsonb_build_object('timestamp', stamp, 'ssvid', t.ssvid,
                            'extrapolated', get_bit(t.extrapolated, i - 1) = 1)
                    ) ORDER BY i))
                FROM ST_DumpPoints(coalesce(t.display_points, t.geometry::geometry)) p
                CROSS JOIN LATERAL (SELECT p.path[1] AS i) n
                CROSS JOIN LATERAL (SELECT to_char(t.display_times[i], 'YYYY-MM-DD"T"HH24:MI:SS') AS stamp) s
                WHERE i <= cardinality(t.display_times)
            ) END
        $$;
        """
    )
    op.execute(
        """
        CREATE FUNCTION public.get_or_create_source_geom(p_source bigint, p_scene bigint, shape geography, fc jsonb)
        RETURNS bigint LANGUAGE plpgsql STRICT AS $$
        DECLARE
            t public.source_geom;
            geom_id bigint;
            matches_display boolean := false;
            fp bytea := sha256(sha256(ST_AsEWKB(shape::geometry, 'XDR')) || sha256(convert_to(fc::text, 'UTF8')));
        BEGIN
            SELECT id INTO geom_id FROM public.source_geom
            WHERE source_id = p_source AND scene_id = p_scene AND fingerprint = fp;
            IF FOUND THEN RETURN geom_id; END IF;

            t.geometry := shape;
            IF GeometryType(shape::geometry) = 'POINT' THEN
                matches_display := public.source_geom_geojson(t) IS NOT DISTINCT FROM fc;
            ELSIF GeometryType(shape::geometry) = 'LINESTRING'
                AND jsonb_typeof(fc->'features') = 'array'
                AND (fc#>'{features,0,properties}') ? 'extrapolated' THEN
                BEGIN
                    SELECT array_agg((f#>>'{properties,timestamp}')::timestamp ORDER BY n),
                           string_agg(CASE WHEN f#>'{properties,extrapolated}' = 'true'::jsonb
                                           THEN '1' ELSE '0' END, '' ORDER BY n)::varbit,
                           CASE WHEN bool_or((f->>'id') IS DISTINCT FROM (f#>>'{properties,timestamp}'))
                                THEN array_agg(f->>'id' ORDER BY n) END
                    INTO t.display_times, t.extrapolated, t.feature_ids
                    FROM jsonb_array_elements(fc->'features') WITH ORDINALITY AS features(f,n);
                    t.ssvid := fc#>'{features,0,properties,ssvid}';
                EXCEPTION WHEN invalid_datetime_format OR datetime_field_overflow OR invalid_time_zone_displacement_value THEN
                    t.display_times := NULL;
                END;
            END IF;
            IF t.display_times IS NOT NULL AND t.ssvid IS NOT NULL THEN
                matches_display := public.source_geom_geojson(t) IS NOT DISTINCT FROM fc;
                IF NOT matches_display THEN
                    -- Some model lines round the last decimal place. Preserve the actual
                    -- display points in their original order and try the full equality check again.
                    BEGIN
                        SELECT ST_Collect(array_agg(ST_SetSRID(ST_MakePoint(
                            (xy->>0)::float8, (xy->>1)::float8), 4326) ORDER BY n))
                        INTO t.display_points
                        FROM jsonb_array_elements(fc->'features') WITH ORDINALITY AS features(f,n)
                        CROSS JOIN LATERAL (SELECT f#>'{geometry,coordinates}' AS xy) c
                        WHERE f#>>'{geometry,type}' = 'Point'
                          AND jsonb_typeof(xy->0) = 'number' AND jsonb_typeof(xy->1) = 'number';
                        matches_display := public.source_geom_geojson(t) IS NOT DISTINCT FROM fc;
                    EXCEPTION WHEN numeric_value_out_of_range THEN
                        matches_display := false;
                    END;
                END IF;
            END IF;
            -- Any remaining difference (e.g. extra legacy properties) keeps the complete FC.
            IF NOT matches_display THEN
                t.original_fc := fc;
                t.display_points := NULL;
                t.display_times := NULL;
                t.extrapolated := NULL;
                t.feature_ids := NULL;
                t.ssvid := NULL;
            END IF;
            INSERT INTO public.source_geom
                (source_id, scene_id, fingerprint, geometry, display_points, display_times, extrapolated, ssvid, feature_ids, original_fc)
            VALUES (p_source, p_scene, fp, shape, t.display_points, t.display_times, t.extrapolated, t.ssvid, t.feature_ids, t.original_fc)
            ON CONFLICT (source_id, scene_id, fingerprint) DO NOTHING RETURNING id INTO geom_id;
            IF geom_id IS NULL THEN
                SELECT id INTO STRICT geom_id FROM public.source_geom
                WHERE source_id = p_source AND scene_id = p_scene AND fingerprint = fp;
            END IF;
            RETURN geom_id;
        END
        $$;
        """
    )
    # Inline payloads remain authoritative while older ASA workers can write them.
    op.execute(
        """
        CREATE VIEW public.slick_source_display AS
        SELECT a.id, a.slick, a.source, a.active, a.git_hash, a.git_tag, a.coincidence_score,
               a.collated_score, a.rank, coalesce(a.geojson_fc::jsonb, public.source_geom_geojson(t)) AS geojson_fc,
               coalesce(a.geometry, t.geometry) AS geometry, a.create_time, a.hitl_verification,
               a.hitl_confidence, a.hitl_user, a.hitl_time, a.hitl_notes
        FROM public.slick_to_source a LEFT JOIN public.source_geom t ON t.id = a.source_geom_id;
        """
    )


def downgrade() -> None:
    op.execute(
        """
        DROP VIEW public.slick_source_display;
        ALTER TABLE public.slick_to_source DROP COLUMN source_geom_id;
        DROP FUNCTION public.get_or_create_source_geom(bigint, bigint, geography, jsonb);
        DROP FUNCTION public.source_geom_geojson(public.source_geom);
        DROP TABLE public.source_geom;
        """
    )
