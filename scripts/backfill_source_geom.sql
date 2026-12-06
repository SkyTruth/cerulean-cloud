-- Run one bounded batch per invocation, e.g.
-- psql "$DB_URL" -v first_id=1 -v last_id=1000 -f scripts/backfill_source_geom.sql
-- Re-run a range to reconcile rows touched by old ASA workers during deployment.
-- After all ranges: ALTER TABLE public.slick_to_source VALIDATE CONSTRAINT slick_to_source_geom_fkey;
\set ON_ERROR_STOP on
WITH candidates AS MATERIALIZED (
    SELECT a.id, a.source, r.sentinel1_grd AS scene, a.geometry, a.geojson_fc
    FROM public.slick_to_source a
    JOIN public.slick s ON s.id = a.slick
    JOIN public.orchestrator_run r ON r.id = s.orchestrator_run
    JOIN public.source src ON src.id = a.source
    JOIN public.source_type st ON st.id = src.type
    WHERE a.id BETWEEN :'first_id'::bigint AND :'last_id'::bigint
      AND r.sentinel1_grd IS NOT NULL AND st.short_name IN ('VESSEL','INFRA','DARK')
    ORDER BY a.id FOR UPDATE OF a
), resolved AS MATERIALIZED (
    SELECT id, public.get_or_create_source_geom(source, scene, geometry, geojson_fc::jsonb) AS geom_id
    FROM candidates
)
UPDATE public.slick_to_source a SET source_geom_id = r.geom_id
FROM resolved r WHERE a.id = r.id AND a.source_geom_id IS DISTINCT FROM r.geom_id;
