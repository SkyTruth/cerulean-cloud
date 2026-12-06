# Generic single-database configuration.

Set your connection to the DB by using the `DB_URL` env var.
```
export DB_URL=DB_URL=postgresql://cerulean-cloud-test-database:*****somepassword*****@34.79.58.65/cerulean-cloud-test-database
```

## Create a revision

```
alembic revision -m "create account table"
```

## Apply revision

```
alembic upgrade head
```

## Source geometry rollout

Revision `f4b29a603d81` adds `public.source_geom`, the nullable
`slick_to_source.source_geom_id` link, and `public.slick_source_display`.
ASA matches can share geometry for the same source and Sentinel-1 scene.
Point and vessel encodings must reproduce the submitted FeatureCollection as
JSONB. If they cannot, the shared row also stores the original display JSON.

During this additive stage the inline `geometry` and `geojson_fc` remain required
and authoritative in the display view. This keeps reads correct during a mixed
deployment if an older worker reranks a match with a changed payload.

After deploying the dual writer and draining older workers, run
`scripts/backfill_source_geom.sql` in bounded ID ranges. It can reconcile links
from earlier writes. Check linked rows directly against the stored payloads:

```sql
SELECT a.id
FROM public.slick_to_source a
JOIN public.source_geom g ON g.id = a.source_geom_id
WHERE public.source_geom_geojson(g) IS DISTINCT FROM a.geojson_fc::jsonb
   OR ST_AsEWKB(g.geometry::geometry) IS DISTINCT FROM ST_AsEWKB(a.geometry::geometry);
```

Confirm that eligible vessel, infrastructure, and dark matches with scenes
have links, then validate `slick_to_source_geom_fkey`. A later release can
switch readers to the shared payloads and retire the inline copies.
