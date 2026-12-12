# Cerulean API v2 with curl

Start with screened detections or go straight to a vessel or structure. [Try the interactive explorer](https://skytruth.github.io/cerulean-cloud/) with fictional data, then switch to Live API when your deployment supports v2. The explorer keeps each request and response available for inspection.

## Quick start

This public OGC API Features service accepts anonymous HTTPS GET requests. In a fresh directory, define the helper below. It saves the unmodified response and prints the HTTP status and exact URL. Record the UTC retrieval time. Replace the public identifier with your organization or handle. **Agents** must use `CERULEAN_UTM_MEDIUM=agentic` and follow the [attribution rules](../SKILL.md#identify-agentic-use-and-the-user) for every request, retry and evidence link.

```sh
API=https://api.cerulean.skytruth.org/collections
CERULEAN_UTM_MEDIUM=api-guide
CERULEAN_UTM_SOURCE=unidentified-api-user
cerulean_get() {
  endpoint=$1
  output=$2
  shift 2
  date -u '+%Y-%m-%dT%H:%M:%SZ'
  curl -fsS --get "$API/$endpoint" \
    --data-urlencode "utm_medium=$CERULEAN_UTM_MEDIUM" \
    --data-urlencode "utm_source=$CERULEAN_UTM_SOURCE" \
    -o "$output" -w 'HTTP %{http_code} %{url_effective}\n' "$@"
}

week=2025-05-01T00:00:00Z/2025-05-08T00:00:00Z
cerulean_get api.curated_slicks/items map.geojson \
  --data-urlencode f=geojson --data-urlencode bbox=11,36,20,43 \
  --data-urlencode "datetime=$week" --data-urlencode bbox-only=true \
  --data-urlencode properties=id,slick_timestamp,area_m2,classification,source_ids,slick_url \
  --data-urlencode sortby=id --data-urlencode limit=100
```

Check status and [completeness](#query-rules) before interpreting results. Remove `bbox-only` for full polygons. Open the returned `slick_url` on the map for imagery. Check `/collections` and `/collections/{collection}/queryables` if a collection or field is unavailable. A deployment without the v2 collections cannot run these queries.

## Collections

| Collection | One feature represents | Key and joins |
|---|---|---|
| `api.curated_slicks` | One active detection passing the [quality screen](#quality-screen) | `id`, a detection identifier |
| `api.source_associations` | One public candidate pair for a curated detection | `id` identifies the pair. `slick_id` joins to the detection. Use `source_type` and `source_ext_id` together. |
| `api.source_catalog` | One infrastructure location with a public match | Text `id` equals the structure’s `source_ext_id`. Geometry is the structure point. |
| `api.classification_catalog` | One review class | Text `id` joins to `classification`. Follow `parent_id` for broader groups. |
| `api.source_type_catalog` | One public source type | Text `id` joins to `source_type`. Keep `ext_id_name` and `citation` with exports. |

Both main collections carry the detection footprint, `scene_id`, `slick_timestamp`, `area_m2`, `slick_confidence`, human review fields and `slick_url`. Geometry on an association describes the slick. Length and perimeter on a detection are in metres. `source_ids` groups public text IDs by type. `source_count` counts visible matches and `verified_source_count` counts their verified subset. Preserve the object with GeoJSON.

## Quality screen

The server applies both gates automatically.

1. The latest human classification takes precedence over the automatic class, including a Land or Sea Ice classification. The effective class must be outside `NOT_OIL` and its descendants. The returned `classification` and `classification_name` are human-only and null without review. `AMBIGUOUS` and `is_event_fragment` alone do not exclude a detection.
2. The maximum score across all active, non-rejected candidates must be positive. **Only when `max_source_score` is null** can `slick_confidence > 0.8` qualify the detection. A zero score or an exact geometric score of 0.8 fails its respective gate. Human review never bypasses this rule.

A public association must be active, non-rejected and either positively scored or verified. `source_score` belongs to that pair. `source_verified` is true or null for undecided. Original `source_rank` values can have gaps. `source_reviewed_at` and `source_review_confidence` concern the pair. The slick’s `reviewed_at` and `review_confidence` concern the detection.

Only `VESSEL`, `INFRA` and `NATURAL` appear as public candidates. DARK identifiers can be shared, so those matches are hidden even though their scores contribute to the maximum. A positive maximum and empty `source_ids` can coexist. Do not infer a hidden type from that discrepancy. See [possible origins](origin.md).

## Recipes

Run these with the helper and `week` from [Quick start](#quick-start). IDs are examples, and the set of curated detections can change.

**One detection, a batch, or a scene.** A detail request returns a single Feature. A list request returns a FeatureCollection. Use `scene_id` from a detection as an equality parameter to retrieve the other curated detections from the image.

```sh
cerulean_get api.curated_slicks/items/4111397 detail.geojson --data-urlencode f=geojson
cerulean_get api.curated_slicks/items origin-slicks.geojson \
  --data-urlencode f=geojson --data-urlencode ids=4111397,4112995 \
  --data-urlencode geom-column=none --data-urlencode sortby=id
cerulean_get api.source_associations/items origin-candidates.geojson \
  --data-urlencode f=geojson --data-urlencode geom-column=none \
  --data-urlencode 'filter=slick_id IN (4111397,4112995)' \
  --data-urlencode sortby=slick_id,id --data-urlencode limit=1000
```

Use these two lists with the [local origin example](origin.md#runnable-example). For a study population, use the actual retrieved IDs in batches of 100. Include all public pairs so you can check `source_count` before taking the positive subset.

**Vessel or structure.** Filter the pair directly. Keep MMSIs as text, including leading zeros. The UTC interval applies to acquisition time. To investigate a structure, substitute `INFRA` and its text ID. To retrieve a location, URL-encode the ID in `api.source_catalog/items/{id}`.

```sh
cerulean_get api.source_associations/items vessel.geojson \
  --data-urlencode f=geojson --data-urlencode source_type=VESSEL \
  --data-urlencode source_ext_id=215371000 --data-urlencode "datetime=$week" \
  --data-urlencode geom-column=none --data-urlencode sortby=id --data-urlencode limit=100
cerulean_get api.source_catalog/items structures.geojson \
  --data-urlencode f=geojson --data-urlencode bbox=11,32,20,42 --data-urlencode sortby=id
```

**Rank large detections, then check reviews.** This example restricts the list to positive matches and full areas over 5 km². Compare against the unfiltered scoped count. For human-classified apparent oil use `classification IN ('ANTHRO','NATURAL','INFRA','VESSEL','OLD_VESSEL','REC_VESSEL','COIN_VESSEL')`. Report ambiguous and unreviewed detections separately.

```sh
cerulean_get api.curated_slicks/items ranked.geojson \
  --data-urlencode f=geojson --data-urlencode bbox=11,36,20,43 --data-urlencode "datetime=$week" \
  --data-urlencode 'filter=area_m2 > 5000000 AND max_source_score > 0' \
  --data-urlencode sortby=-max_source_score,id --data-urlencode limit=100
cerulean_get api.classification_catalog/items classes.geojson --data-urlencode f=geojson --data-urlencode limit=100
cerulean_get api.source_type_catalog/items types.geojson --data-urlencode f=geojson --data-urlencode limit=100
```

## Query rules

- Scope by time, bbox or IDs. `bbox=west,south,east,north` uses WGS84 degrees and selects intersections without clipping. Split antimeridian crossings into two boxes and deduplicate IDs. For a polygon use a closed ring in CQL2, such as `S_INTERSECTS(geometry, POLYGON((14 36, 15 36, 15 37, 14 37, 14 36)))`.
- `datetime` on both main collections uses image time with full UTC timestamps. Include the start and exclude the end. For a whole day, end at the following midnight. Use `sortby=-slick_timestamp,-id` for newest first.
- `filter` accepts CQL2 comparisons, `IN`, `AND`, `OR` and `IS NULL`. Apply supported conditions on the server. For positive matches use `source_score > 0`. Keep verified-only pairs distinct.
- `limit` defaults to 10 and tops out at 50,000. For a count use `limit=1`, `geom-column=none` and `properties=id`, then read `numberMatched`. The database still counts the full selection. For maps, request `bbox-only=true` and selected `properties`. For small ID batches use `ids=`.
- For a full retrieval use a stable sort ending in `id`. Save each page separately. Increase `offset` by the actual `numberReturned`, preserving all other parameters. Verify it equals the number of features on that page. Stop only when unique IDs equal `numberMatched`. Retry a fresh window on changed totals, duplicates or an early empty page. A failed or incomplete request gives an unknown total.
- Use `f=geojson` explicitly to preserve features and nested IDs. Use `f=csv` for flat exports. Keep raw files separate from analysis. Check geometry format and record any conversion.
- Stop on 401 or 403. Correct malformed requests and parameters on 400 or 422. Check availability on 404. Back off on 429, 502, 503 or 504. Bound retries and report persistent failures.

## Refreshes

Report the most recent seven days of images separately as provisional. Query a rolling window again for late matches. A null `vessel_analyzed_at` or `infrastructure_analyzed_at` means no completion time is recorded. `created_at` and `association_created_at` are creation times. Rescoring, review and deactivation can change results without advancing them. Periodically reconcile earlier windows, replace removed associations and account for new IDs after reprocessing. Record `processing_git_tag`, `source_git_tag` and `source_git_hash` when present.

## Coverage context

V2 returns scene identifiers on detections. It cannot count scenes without detections or establish imagery coverage. For a named area, intersect full footprints locally with a documented boundary or use the [map](computer-use.md). A bbox alone does not establish membership. When inventory footprints are available separately, intersect them with the area, union overlaps in an equal-area projection and report the area fraction observed at least once. Include acquisition dates and gaps to both period boundaries. Disclose unavailable coverage and the [limits of interpretation](methodology.md#coverage-context).
