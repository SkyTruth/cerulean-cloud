"""Give public areas persistent Cerulean IDs independent of the boundary provider."""

from alembic import op

revision = "d924ccf6b031"
down_revision = "bc45a70eb891"
branch_labels = None
depends_on = None

_PUBLIC_AREA_TYPES = "ARRAY['EEZ', 'IHO', 'MPA']"


def upgrade() -> None:
    op.execute(f"""
        -- Each public code identifies one catalog entry.
        CREATE UNIQUE INDEX idx_api_area_type ON public.aoi_type (short_name)
        WHERE short_name = ANY ({_PUBLIC_AREA_TYPES});

        -- Publish only approved types. Advance the version together with rebuilt matches.
        CREATE TABLE api_private.area_publication (
            area_type text PRIMARY KEY CHECK (area_type <> 'USER'),
            area_version text NOT NULL
        );
        INSERT INTO api_private.area_publication
        SELECT unnest({_PUBLIC_AREA_TYPES}), '1';

        -- Retain IDs when an old boundary is retired. Provider IDs need not be unique.
        CREATE TABLE api_private.area_identity (
            id bigint PRIMARY KEY,
            area_type text NOT NULL CHECK (area_type <> 'USER'),
            legacy_id bigint UNIQUE REFERENCES public.aoi(id) ON DELETE SET NULL
        );
        INSERT INTO api_private.area_identity
        SELECT a.id, p.area_type, a.id FROM public.aoi a
        JOIN public.aoi_type t ON t.id = a.type
        JOIN api_private.area_publication p ON p.area_type = t.short_name
        WHERE NOT EXISTS (SELECT FROM public.aoi_user WHERE aoi_id = a.id);

        CREATE VIEW api.area_type_catalog AS
        SELECT p.area_type AS id, t.long_name AS name, t.citation, t.source_url, p.area_version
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

        CREATE VIEW api.area_catalog AS
        SELECT id, name, area_type, identifiers, area_version FROM api_private.areas;

        -- Search by each sovereign name without duplicating catalog rows.
        CREATE VIEW api_private.area_search_terms AS
        SELECT a.id, unnest(e.sovereigns) AS name
        FROM api_private.areas a JOIN public.aoi_eez e ON e.aoi_id = a.legacy_id
        WHERE a.area_type = 'EEZ';

        -- Both search directions use the same visibility rules and recorded intersections.
        CREATE VIEW api_private.area_matches AS
        SELECT l.slick AS slick_id, a.id AS area_id, a.area_type, a.name AS area_name,
               a.area_version, 'intersection'::text AS match_type, 0::float8 AS distance_m
        FROM public.slick_to_aoi l JOIN api_private.areas a ON a.legacy_id = l.aoi;

        CREATE VIEW api.area_associations AS
        SELECT m.slick_id || ':' || m.area_id AS id, m.*, s.slick_timestamp
        -- Order the matches before applying the curated screen to large areas.
        FROM (SELECT * FROM api_private.area_matches ORDER BY slick_id, area_id) m
        JOIN api.curated_slicks s ON s.id = m.slick_id;
    """)


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '3s'")
    op.execute("""
        DROP VIEW api.area_associations, api_private.area_matches, api_private.area_search_terms,
                  api.area_catalog, api_private.areas, api.area_type_catalog;
        DROP TABLE api_private.area_identity, api_private.area_publication;
        DROP INDEX public.idx_api_area_type;
    """)
