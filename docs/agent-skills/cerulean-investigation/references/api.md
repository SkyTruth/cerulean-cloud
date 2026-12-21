# Cerulean API v2 with curl

Start with screened detections or go straight to a vessel or structure. The [interactive explorer](https://skytruth.github.io/cerulean-cloud/) defaults to PROD. Check the selected server before pressing **Send**. You can inspect each request and response in the explorer.

Cerulean map links point to production. Only follow them for production records. TEST IDs can refer to different records.

## Quick start

This public OGC API Features service accepts anonymous HTTPS GET requests and [read-only POST searches](#post-a-detailed-polygon). In a fresh directory, define the helper below. It saves the unmodified response and prints the HTTP status and exact URL. Record the UTC retrieval time. Replace the public identifier with your organization or handle. **Agents** must use `CERULEAN_UTM_MEDIUM=agentic` and follow the [attribution rules](../SKILL.md#identify-agentic-use-and-the-user) for every API request and retry. Keep returned map links unchanged.

```sh
API=https://api.cerulean.skytruth.org/collections
CERULEAN_UTM_MEDIUM=api-guide
CERULEAN_UTM_SOURCE=unidentified-api-user
cerulean_get() {
  endpoint=$1
  output=$2
  shift 2
  date -u '+%Y-%m-%dT%H:%M:%SZ'
  curl -fsS --get "$API/$endpoint" --dump-header "$output.headers" \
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
| `api.source_associations` | One public candidate pair for a curated detection | `id` identifies the pair. `slick_id` joins to the detection. For an identified source, use `source_type` and `source_ext_id` together. For anonymous matches, use `source_type=DARK`. |
| `api.scene_inventory` | One recorded Sentinel-1 scene, including scenes without detections | Join on `scene_id`. Use numeric `id` for pagination. |
| `api.raw_detections` | One retained detection, including inactive rows and false positives | Same `id` as a curated record. Use for [ID recovery and screening audits](#recover-a-missing-id). |
| `api.classification_catalog` | One review class | Text `id` joins to `classification`. Follow `parent_id` for broader groups. |
| `api.source_type_catalog` | One public source type | Text `id` joins to `source_type`. Keep `provider`, `source_url`, `ext_id_name` and `citation` with exports. |
| `api.area_type_catalog` | One public boundary type | Use `id` as `area_type`. Keep the citation and version. |
| `api.area_catalog` | One named public area | Use the numeric Cerulean `id` as `area_id`. |
| `api.area_associations` | One recorded area match for a curated detection | Join on `slick_id` and `area_id`. |

Curated slicks and source associations carry the detection footprint, `scene_id`, `slick_timestamp`, `area_m2`, `geometric_slick_potential` and `slick_url`. Length and perimeter are in metres. HTML rounds measurements for readability. Use machine-readable formats for calculations.

On a curated slick, `source_count` equals the total number of entries across all the arrays in `source_ids`, including DARK. Two vessel IDs and one DARK ID give a count of three. With no public matches, the count is zero and `source_ids` is `{}`. Preserve these groups with GeoJSON.

`verified_source_count` is null until a person reviews the slick (`reviewed_at`). After review it counts public matches with `source_verified=true`. Zero means none are verified. Some pairs may still be undecided. Individual source decisions remain available on associations even before the slick review.

## Named areas

```sh
cerulean_get api.area_type_catalog/items types.geojson --data-urlencode limit=100
cerulean_get api.area_catalog/items areas.geojson \
  --data-urlencode q=mediterranean --data-urlencode area_type=IHO
```

Text matches any part of an area name or EEZ sovereign name, ignoring case. Try `q=french` or `q=france` with `area_type=EEZ`. The latter can include shared claims. Omit the type to search across datasets. Digits alone, such as `q=5677`, search only for an exact provider ID. Preserve leading zeros.

Check every page. Multiple areas can share a provider ID. Confirm the names, types and `identifiers`, then pass the selected Cerulean `id` values as `area_id`. To reopen a saved area, use `api.area_catalog/items/{id}`.

```sh
# Set area_ids to the selected Cerulean IDs, separated by commas.
cerulean_get api.curated_slicks/items regional.geojson \
  --data-urlencode "area_id=${area_ids:?Choose IDs from areas.geojson}" --data-urlencode "datetime=$week"
cerulean_get api.area_associations/items matches.geojson --data-urlencode "slick_id=${slick_id:?Choose a detection ID}"
```

The first query returns each slick once across all selected areas. The second returns one row per match. The type catalog lists `identifier_names`, `match_method` (intersection) and `buffer_m` (0). Slicks keep their full outlines. The curated `area_ids` object groups public catalog IDs by area type. Filter with `area_id`. Use `area_url` from the catalog to open the map with the past year selected. Save the area IDs, `area_version` and provider credit. Refresh matches when a version changes, independently of detection timestamps. Recheck an unavailable ID in the catalog. Missing matches cannot establish coverage. For a specific edition or coverage calculation, obtain the dated boundary separately.

**Find a source's candidate slicks in those areas.** On `api.curated_slicks/items`, supply `source_type` and `source_ext_id` together. Use a code from `api.source_type_catalog` and the exact text ID, including leading zeros. Omit `area_id` to search across all areas.

```sh
cerulean_get api.curated_slicks/items regional-vessel.geojson \
  --data-urlencode "area_id=${area_ids:?Choose IDs from areas.geojson}" \
  --data-urlencode source_type=VESSEL --data-urlencode source_ext_id=215371000 \
  --data-urlencode "datetime=$week" --data-urlencode f=geojson
```

Each slick must intersect at least one selected area and have a public match to this source at any rank. Each appears once, even across overlapping areas. The filters leave `area_ids`, `source_ids` and counts intact. Use `api.source_associations` for the individual match’s score, rank and review.

## Quality screen

The API screens for potential human-caused oil pollution. The same decision controls `api.curated_slicks`, source and area associations, and each scene’s curated count.

1. Exclude inactive detections, regardless of review.
2. Use the latest human classification. Include `ANTHRO` and its subclasses regardless of score, even with zero matches. Exclude `NATURAL` and `NOT_OIL` and their subclasses. These decisions apply to the slick alone.
3. Without a human classification, exclude automatic `LAND` and `SEA_ICE` masks. Other automatic classes have no effect.
4. For the remaining unreviewed detections and for `AMBIGUOUS` reviews, the maximum score across active, non-rejected candidates must exceed 0. **Only when `max_source_score` is null** can `geometric_slick_potential > 0.8` qualify the detection. Equality at either threshold fails.

A public association must be active, non-rejected and either above the source threshold or verified. `source_score`, `source_verified` and `source_reviewed_at` concern that pair. A null verification means undecided. Original `source_rank` values can have gaps. `slick_classification` and `slick_classification_name` describe the human review of the slick.

Search `api.source_associations` by `source_type` for `VESSEL`, `INFRA`, `NATURAL` or `DARK`. For radar detections without a confident AIS match, filter by `source_type=DARK`. The DARK `source_ext_id` encodes estimated length and can repeat across detections. Avoid filtering by that ID or using it to identify a vessel. Use the association `id` for a specific match. DARK has no profile URL. See [possible origins](origin.md).

## Recipes

Run these with the helper and `week` from [Quick start](#quick-start). IDs are examples, and the set of curated detections can change.

**One detection, a batch, or a scene.** A detail request returns a single Feature. A list request returns a FeatureCollection. Use `scene_id` from a detection as an equality parameter to retrieve the other curated detections from the image.

```sh
cerulean_get api.curated_slicks/items/4111397 detail.geojson --data-urlencode f=geojson
cerulean_get api.curated_slicks/items origin-slicks.geojson \
  --data-urlencode f=geojson --data-urlencode count=exact --data-urlencode ids=4111397,4112995 \
  --data-urlencode geom-column=none --data-urlencode sortby=id
cerulean_get api.source_associations/items origin-candidates.geojson \
  --data-urlencode f=geojson --data-urlencode count=exact --data-urlencode geom-column=none \
  --data-urlencode 'filter=slick_id IN (4111397,4112995)' \
  --data-urlencode sortby=slick_id,id --data-urlencode limit=1000
```

Use these two lists with the [local origin example](origin.md#runnable-example). For a study population, use the actual retrieved IDs in batches of 100. Include all public pairs so you can check `source_count` and each pair’s full `updated_at` before separating positive and verified evidence.

**Vessel or structure.** Filter the pair directly. Keep MMSIs as text, including leading zeros. The UTC interval applies to acquisition time. To investigate a structure, substitute `INFRA` and its text ID. Open `source_url` for a profile or consult [Global Fishing Watch](https://globalfishingwatch.org/datasets-and-code/) for structure locations.

```sh
cerulean_get api.source_associations/items vessel.geojson \
  --data-urlencode f=geojson --data-urlencode source_type=VESSEL \
  --data-urlencode source_ext_id=215371000 --data-urlencode "datetime=$week" \
  --data-urlencode geom-column=none --data-urlencode sortby=id --data-urlencode limit=100
```

**Find a review class and its subclasses.** On `api.curated_slicks` and `api.raw_detections`, `classification=anthro` finds human reviews labeled `ANTHRO`, `INFRA`, `VESSEL` or any more specific subclass, including `COIN_VESSEL`. Each result keeps its actual review code. Try the same parameter on `api.classification_catalog/items` to list the included codes. For only the parent label use `filter=classification = 'ANTHRO'`. On `api.source_associations`, use `slick_classification=anthro` for the same hierarchy.

**Rank large detections, then check reviews.** This example restricts the list to positive matches and full areas over 5 km². Compare against the unfiltered scoped count. For all human-classified anthropogenic detections in the area and time window, use `classification=ANTHRO` without the area and score thresholds. Report ambiguous and unreviewed detections separately.

```sh
cerulean_get api.curated_slicks/items ranked.geojson \
  --data-urlencode f=geojson --data-urlencode bbox=11,36,20,43 --data-urlencode "datetime=$week" \
  --data-urlencode 'filter=area_m2 > 5000000 AND max_source_score > 0' \
  --data-urlencode sortby=-max_source_score,id --data-urlencode limit=100
cerulean_get api.classification_catalog/items classes.geojson --data-urlencode f=geojson --data-urlencode limit=100
cerulean_get api.source_type_catalog/items types.geojson --data-urlencode f=geojson --data-urlencode limit=100
```

## Search with a custom polygon

Replace `bbox` with a CQL2 `filter`. Write each pair as longitude then latitude in WGS84 degrees. Repeat the first pair to close the ring. The server returns whole slicks that touch or overlap the polygon.

```sh
day=2020-08-01T00:00:00Z/2020-08-02T00:00:00Z
cerulean_get api.curated_slicks/items triangle.geojson \
  --data-urlencode f=geojson --data-urlencode "datetime=$day" \
  --data-urlencode 'filter=S_INTERSECTS(geometry,POLYGON((48.7 28.1,49 28.1,48.7 28.4,48.7 28.1)))' \
  --data-urlencode limit=100
```

To use a GeoJSON polygon, pass the geometry as the second argument in a CQL2 JSON filter. This requests the same triangle.

```sh
cerulean_get api.curated_slicks/items triangle-json.geojson \
  --data-urlencode f=geojson --data-urlencode "datetime=$day" \
  --data-urlencode filter-lang=cql2-json \
  --data-urlencode 'filter={"op":"s_intersects","args":[{"property":"geometry"},{"type":"Polygon","coordinates":[[[48.7,28.1],[49,28.1],[48.7,28.4],[48.7,28.1]]]}]}' \
  --data-urlencode limit=100
```

For GET, aim for **8,000 bytes or less** for the complete encoded URL, including other parameters and room for pagination. This [HTTP compatibility target](https://www.rfc-editor.org/rfc/rfc9110.html#section-4.1) fits roughly **340 vertices in compact CQL2 text** or **250 in CQL2 JSON** for a single ring with positive two-digit coordinates at six decimal places. The repeated closing point takes space. More digits, negative signs and extra rings reduce the count.

Limits vary by client and server. On TEST, a 65,221-byte CQL2 text URL with 2,950 vertices worked. A 65,661-byte URL with 2,970 returned HTTP 413. Even a successful 8,241-byte request lost the next-page header. Check the GeoJSON `links` array before stopping.

### POST a detailed polygon

For long URLs or HTTP 413/414 on GET, send the full outline in the JSON body of `POST /collections/{collectionId}/search`. This read-only search returns GeoJSON. Use a spatial v2 collection and put a GeoJSON Polygon or MultiPolygon in `intersects`. The same triangle looks like this.

```sh
cat > search.json <<'JSON'
{
  "intersects": {
    "type": "Polygon",
    "coordinates": [[[48.7,28.1],[49,28.1],[48.7,28.4],[48.7,28.1]]]
  },
  "datetime": "2020-08-01T00:00:00Z/2020-08-02T00:00:00Z",
  "limit": 100
}
JSON
curl -fsS "$API/api.curated_slicks/search?utm_medium=$CERULEAN_UTM_MEDIUM&utm_source=$CERULEAN_UTM_SOURCE" \
  -H 'Content-Type: application/json' --data-binary @search.json \
  --dump-header page-1.headers -o page-1.geojson
```

- `datetime` and `limit` are optional body fields. Use `datetime` only on collections with a time field. Add `&count=exact` to the initial URL for a total.
- **POST the same body to each next URL** in the HTTP `Link` header or GeoJSON `links` array. Keep the body with the URL to reproduce the search. Each page uses a short cursor or offset.
- Keep the JSON body within 5 MB (5,000,000 bytes). Use up to 50,000 WGS84 longitude and latitude pairs across all rings, including closing points.
- Each edge may span at most 180° of longitude. Add intermediate vertices along wider edges. Split polygons that cross the date line and avoid self-intersections.
- For larger outlines or to keep the exact boundary local, query the bounding box, retrieve [every page](#query-rules) of full geometries and intersect them locally. The box count can include slicks outside the polygon.

## Query rules

- V2 `/items` searches return HTTP 422 for unknown, repeated or empty filters. Match the collection’s field names exactly. Attribution keys (`utm_*` and `tag`) are exempt. Use `properties=` to omit all properties.
- Scope by time, [polygon](#search-with-a-custom-polygon), bbox or IDs. `bbox=west,south,east,north` uses WGS84 degrees and selects intersections without clipping. Split antimeridian crossings into two boxes and deduplicate IDs.
- `datetime` defaults to image time. For [refreshes](#refreshes), add `datetime-column=updated_at`. Use full UTC timestamps. With both endpoints provided, the start is included and the end is excluded. An open start (`../end`) includes the end instant. For a whole day, end at the following midnight. Use `sortby=-slick_timestamp,-id` for newest first.
- `filter` accepts CQL2 comparisons, `IN`, `AND` and `OR`. Group mixed `AND` and `OR` conditions with parentheses. For positive matches use `source_score > 0`. Keep verified-only pairs distinct. Older deployments can return the same rows for `IS NOT NULL` as for `IS NULL`. Until you verify the deployment, check nulls locally on a complete, scoped result.
- `limit` defaults to 10 and tops out at 50,000. Start with 100. With the default `count=none`, GeoJSON reports `numberMatched: null`. For a total, repeat the original scope without a cursor using `count=exact`, `limit=1`, `bbox-only=true` and `properties=id`. Read `numberMatched`. A global count can time out. Keep geometry enabled for `bbox` queries. For small ID batches use `ids=`.
- For downloads keep ascending `id` order. Save each page separately and follow the HTTP `Link` with `rel="next"` in the saved headers. For numeric IDs it resumes after the last returned ID using `cursor`. Text IDs and other sorts use offsets. If the header lacks a next link, check GeoJSON `links` for `rel="next"` and follow its offset relative to any cursor. With `count=exact`, use the GeoJSON links. Keep a stable sort ending in `id`.
- Stop when there is no next link. Verify `numberReturned` against the features on each page. Keep both `cursor` and `offset` when both appear in a link. Pages do not share a snapshot. For reported totals reconcile unique IDs with the exact count. Equal totals can still hide a change in membership. If totals change, IDs repeat or any next link returns an empty page, discard the partial download and restart from the first page. A failed or incomplete request gives an unknown total.
- Use `f=geojson` explicitly to preserve features and nested IDs. V2 timestamps include a UTC offset. Use `f=csv` for flat exports. For a single row, use `/items?ids=123&f=csv` to get plain WKT. The `/items/123` CSV route wraps geometry in tuple syntax. An empty CSV selection returns HTTP 204 with no body. Keep raw files separate from analysis. Check geometry format and record any conversion.
- Stop on 401 or 403. Correct malformed requests and parameters on 400 or 422. Check availability on 404. For a 504 query timeout, narrow the time or area or omit `count=exact` before retrying. Back off on 429, 502 or 503. Bound retries and report persistent failures.

## Recover a missing ID

If a saved ID disappears from `api.curated_slicks`, check that the deployment lists `api.raw_detections`. Query that ID directly. A missing raw record establishes only that it is unavailable. Keep the original evidence and retrieval time.

```sh
cerulean_get api.raw_detections/items audit.geojson \
  --data-urlencode ids=4111397 --data-urlencode f=geojson \
  --data-urlencode properties=id,active,is_curated,curation_exclusion_reason,classification,scene_id,updated_at
```

`is_curated=true` matches the current screen. Otherwise `curation_exclusion_reason` gives the first failed check in order.

| Reason | Interpretation |
|---|---|
| `inactive` | Retired during reprocessing. A replacement may never appear. |
| `reviewed_not_oil` | The latest human classification is `NOT_OIL` or a descendant. |
| `reviewed_natural` | The latest human classification is `NATURAL` or a descendant, such as a natural oil seep. |
| `land_mask` | The land mask applies and there is no human classification. |
| `sea_ice_mask` | The sea ice mask applies and there is no human classification. |
| `low_source_score` | The best eligible score is at or below the current threshold of 0. |
| `missing_geometric_slick_potential` | Both eligible score and geometric potential are unavailable. This alone cannot establish processing status. |
| `low_geometric_slick_potential` | There is no eligible score and geometric potential is at most 0.8. |

Excluded detections have null source counts and IDs. Never infer an association from their scores. For a screening audit, scope the raw request by area and time and use `active=true` to exclude superseded runs. Count curated IDs separately.

A shared scene alone cannot establish succession. The raw view shows the current state of retained records, without prior versions or physically deleted rows.

## Refreshes

Treat images from the most recent seven days as provisional. Source matching and review can change the set of curated detections. Save `processing_git_tag` when available.

Raw detections, curated slicks and their current source matches share the detection’s `updated_at`. A human review or a source match added, rescored or removed today can update an old image. Creation times stay unchanged. Check [area versions](#named-areas) separately for boundary changes.

For detections that predate change tracking, `updated_at` is the latest recorded time of detection creation, slick review, match creation or source review, including inactive and rejected matches. Older rescoring, removals and deactivations may have left no timestamp.

**Saved polygon POST searches** require a full refresh. The [search endpoint](#post-a-detailed-polygon) rejects `ids`. Start at the original URL without a cursor or offset. POST the saved body to that URL and every next link. Rebuild the report and any saved matches from the complete result, checking matches as in step 4 below. Keep the previous report until the refresh succeeds.

**For a filtered GET report** use the following steps.

1. Record the UTC start of the initial full download. If your previous download had blank update times, refresh it in full once. Historical timestamps can predate your last sync.
2. Poll all pages of `api.raw_detections/items` with `datetime-column=updated_at`, `datetime=start/end` and `sortby=id`. Leave off the report filters so records leaving the selection remain visible. Start each UTC window before the previous successful end, for example by one hour. A transaction that commits later than this overlap can still be missed.
3. Rerun the saved `api.curated_slicks` query for changed `ids` in batches of 100, starting on the first page. Keep the original acquisition dates, area, source and other filters. Intersect with any original ID list. A slick can lose a vessel match and still have `is_curated=true`. Remove changed IDs absent from the complete filtered result and their matches. Insert or update the returned slicks.
4. For each returned slick, replace **all** its matches from `api.source_associations/items?slick_id=ID`, including an empty result. Check the total against `source_count` and each pair’s full `updated_at` against the slick’s. On a mismatch, missing pair timestamp or failed page, keep the previous copy and retry. Save the new copy and advance the window only after all checks pass.
5. Rerun the full report for rankings, moving date windows or changes to boundary versions or screening rules. Reclassifying records through a view leaves their historical timestamps intact. Periodically reconcile against a full download for hard deletes and vocabulary changes.

## Coverage context

Use `api.scene_inventory` for recorded Sentinel-1 footprints, including successful runs with zero detections. Filter by UTC acquisition start using `datetime`. Retrieve every page and retain full geometry.

```sh
cerulean_get api.scene_inventory/items scenes.geojson \
  --data-urlencode f=geojson --data-urlencode bbox=11,36,20,43 \
  --data-urlencode "datetime=$week" --data-urlencode sortby=id --data-urlencode limit=100
```

Each `scene_id` appears once with its latest attempt, ordered by inference start then run ID. On success, `raw_detection_count` counts all retained detections from that attempt and `curated_slick_count` counts those currently passing the screen. These are whole-scene totals. A zero is a valid count. Both counts are null for a failed, unfinished or absent attempt. A finished attempt has a `processed_at` time even if it failed. Use `filter=raw_detection_count IS NOT NULL` for successfully processed coverage.

Use `datetime-column=updated_at` with `datetime` to revisit scenes by the latest run time or tracked change to its detections. Reviews and matching can change curated totals after processing. Neither count establishes that source matching has finished.

Cerulean records only a subset of acquisitions. A recorded footprint cannot establish usable conditions across the entire scene. Intersect footprints with a documented boundary, union overlaps in an equal-area projection and report the area fraction covered at least once. Include acquisition dates and gaps to both period boundaries. A bbox alone cannot establish named-area membership. Use the [map](computer-use.md) or a documented local boundary. Disclose missing coverage and the [limits of interpretation](methodology.md#coverage-context).
