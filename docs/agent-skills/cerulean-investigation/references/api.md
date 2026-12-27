# Cerulean API v2 with curl

Start with screened detections or go straight to a vessel or structure. The [interactive explorer](https://skytruth.github.io/cerulean-cloud/) runs these queries in the browser and shows each request and response. For saved v1 queries, see the [v1 page](legacy-v1.md).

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
  --data-urlencode properties=id,slick_timestamp,area_m2,classification,vessel_analysis,source_ids,slick_url \
  --data-urlencode sortby=id --data-urlencode limit=100
```

This returns at most 100 slicks. Check the status and [download every page](#download-every-page) before interpreting results. Remove `bbox-only` for full polygons. Open the returned `slick_url` on the map for imagery. Check `/collections` and `/collections/{collection}/queryables` if a collection or field is unavailable. A deployment without the v2 collections cannot run these queries.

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
| `api.area_catalog` | One named public area | Use its full text `id` as `area_id`. |
| `api.area_associations` | One recorded area match for a curated detection | Join on `slick_id` and `area_id`. |

Curated slicks and source associations carry the detection footprint, `scene_id`, `slick_timestamp`, `area_m2`, `geometric_slick_potential` and `slick_url`. Length and perimeter are in metres. HTML rounds measurements for readability. Use machine-readable formats for calculations.

On a curated slick, `source_count` equals the total number of entries across all the arrays in `source_ids`, including DARK. Two vessel IDs and one DARK ID give a count of three. With no public matches, the count is zero and `source_ids` is `{}`. Read an empty list together with [`vessel_analysis`](#vessel-comparison). Preserve these groups with GeoJSON.

`verified_source_count` is null until a person reviews the slick (`reviewed_at`). After review it counts public matches with `source_verified=true`. Zero means none are verified. Some pairs may still be undecided. Individual source decisions remain available on associations even before the slick review.

### Vessel comparison

Infrastructure matching runs right after detection. Vessel tracks usually arrive about three days after the image, so vessels and dark vessels are compared later. `vessel_analysis` on curated slicks and raw detections records whether that has happened.

| `vessel_analysis` | Meaning |
|---|---|
| `complete` | Cerulean finished comparing this slick with vessel tracks. An empty vessel list means that none matched. |
| `skipped` | The slick is too compact (`aspect_ratio_factor` of 0.35 or less), so vessels and dark vessels were not compared. Older matches can still appear. |
| `not_recorded` | No finished comparison is on record. Treat a missing vessel as unknown. |

Report “no vessel matched” only for `complete`. With the other two values, do not read a lone infrastructure match as the likely origin, because no vessel was compared.

## Named areas

**Check for published types first.** API v2 can run before shared-datasets publishes
any boundaries. An empty type catalog and `area_ids: null` on a slick mean named
area filtering is unavailable. Use a [polygon](#search-with-a-custom-polygon) or
a bounding box in the meantime. Never drop an unavailable filter and report
the unfiltered count.

```sh
cerulean_get api.area_type_catalog/items area-types.geojson \
  --data-urlencode sortby=id --data-urlencode limit=100
```

If the type catalog includes `IHO`, look up sea areas by name.

```sh
cerulean_get api.area_catalog/items areas.geojson \
  --data-urlencode q=mediterranean --data-urlencode area_type=IHO \
  --data-urlencode sortby=id --data-urlencode limit=100
```

Text matches any part of an area name or EEZ sovereign name, ignoring case. Try `q=french` or `q=france` with `area_type=EEZ`. The latter can include shared claims. Omit the type to search across datasets. Digits alone, such as `q=5677`, search only for an exact provider ID. Preserve leading zeros.

Check every page. Copy the full `id` from the chosen catalog item, including
the type prefix. For example, `q=5677` can find `EEZ:5677`. A bare number is
a search term. To reopen a saved area, use `api.area_catalog/items/{id}`.

When `MPA` is listed, `q=2628&area_type=MPA` finds the Great Barrier Reef.
`MPA:2628` selects every parcel of that WDPA site in the published release.
A slick intersecting two parcels appears once, with one site association.
Keep the version with a dated report. A saved search follows current membership.

```sh
# Set area_ids to the selected catalog IDs, separated by commas.
cerulean_get api.curated_slicks/items regional.geojson \
  --data-urlencode "area_id=${area_ids:?Choose IDs from areas.geojson}" --data-urlencode "datetime=$week" \
  --data-urlencode sortby=id --data-urlencode limit=1000
cerulean_get api.area_associations/items matches.geojson \
  --data-urlencode "slick_id=${slick_id:?Choose a detection ID}" \
  --data-urlencode sortby=area_id --data-urlencode limit=1000
```

The first query returns each slick once across all selected areas. The second
returns one row per slick and public area. An association ID such as
`123:MPA:2628` combines `slick_id` and the full `area_id`. Use those fields
directly. Check the type catalog for `identifier_names`, `match_method`,
`buffer_m` and citation. Use `area_url` to open the map when provided.

Slicks keep their full outlines. The `area_ids` object includes every published
type. An empty list means no recorded match for that type. A missing type is
unavailable. An unavailable ID rejects the entire filter with HTTP 422.
Save area IDs, `area_version` and provider credit. Refresh matches when a type
appears, disappears or changes version, independently of detection timestamps.
For coverage calculations,
obtain the dated boundary separately.

**Find a source's candidate slicks in those areas.** On `api.curated_slicks/items`, supply `source_type` and `source_ext_id` together. Use a code from `api.source_type_catalog` and the exact text ID, including leading zeros. Omit `area_id` to search across all areas.

```sh
cerulean_get api.curated_slicks/items regional-vessel.geojson \
  --data-urlencode "area_id=${area_ids:?Choose IDs from areas.geojson}" \
  --data-urlencode source_type=VESSEL --data-urlencode source_ext_id=215371000 \
  --data-urlencode "datetime=$week" --data-urlencode f=geojson \
  --data-urlencode sortby=id --data-urlencode limit=1000
```

Each slick must intersect at least one selected area and have a public match to this source at any rank. Each appears once, even across overlapping areas. The filters leave `area_ids`, `source_ids` and counts intact. Use `api.source_associations` for the individual match’s score, rank and review.

## Quality screen

The API screens for potential human-caused oil pollution. **Curated means that a slick passed this automatic screen.** It does not mean that a person selected or checked it. `reviewed_at` shows which slicks have a human review. The same decision controls `api.curated_slicks`, source and area associations, and each scene’s curated count.

1. Exclude inactive detections, regardless of review.
2. Use the latest human classification. Include `ANTHRO` and its subclasses regardless of score, even with zero matches. Exclude `NATURAL` and `NOT_OIL` and their subclasses. These decisions apply to the slick alone.
3. Without a human classification, exclude automatic `LAND` and `SEA_ICE` masks. Other automatic classes have no effect.
4. For the remaining unreviewed detections and for `AMBIGUOUS` reviews, include the detection if a person verified any of its active vessel, infrastructure or dark-vessel matches, whatever the score.
5. Otherwise `max_source_score` must exceed 0. **Only when `max_source_score` is null** can `geometric_slick_potential > 0.8` qualify the detection. Equality at either threshold fails.

`max_source_score` is the highest score among active, non-rejected `VESSEL`, `INFRA` and `DARK` matches. It is null when there are none. The screen ignores natural seep matches, whatever their score or verification.

A public association must be active, non-rejected and either above the source threshold or verified. `source_score`, `source_verified` and `source_reviewed_at` concern that pair. A null verification means undecided. Original `source_rank` values can have gaps. `slick_classification` and `slick_classification_name` describe the human review of the slick.

Search `api.source_associations` by `source_type` for `VESSEL`, `INFRA`, `NATURAL` or `DARK`. For radar detections without a confident AIS match, filter by `source_type=DARK`. The DARK `source_ext_id` encodes estimated length and can repeat across detections. Avoid filtering by that ID or using it to identify a vessel. Use the association `id` for a specific match. DARK has no profile URL. See [possible origins](origin.md).

## Recipes

Run these with the helper and `week` from [Quick start](#quick-start). IDs are examples, and the set of curated detections can change.

**One detection, a batch, or a scene.** A detail request returns a single Feature. A list request returns a FeatureCollection. Use `scene_id` from a detection as an equality parameter to retrieve the other curated detections from the image.

```sh
cerulean_get api.curated_slicks/items/4111397 detail.geojson --data-urlencode f=geojson
cerulean_get api.curated_slicks/items origin-slicks.geojson \
  --data-urlencode f=geojson --data-urlencode count=exact --data-urlencode ids=4111397,4112995 \
  --data-urlencode geom-column=none --data-urlencode sortby=id --data-urlencode limit=100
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

**Rank large detections, then check reviews.** Scores order matches for review. They are not probabilities of oil or of a source. This example restricts the list to positive matches and full areas over 5 km². Compare against the unfiltered scoped count. For all human-classified anthropogenic detections in the area and time window, use `classification=ANTHRO` without the area and score thresholds. Report ambiguous and unreviewed detections separately.

```sh
cerulean_get api.curated_slicks/items ranked.geojson \
  --data-urlencode f=geojson --data-urlencode bbox=11,36,20,43 --data-urlencode "datetime=$week" \
  --data-urlencode 'filter=area_m2 > 5000000 AND max_source_score > 0' \
  --data-urlencode sortby=-max_source_score,id --data-urlencode limit=100
cerulean_get api.classification_catalog/items classes.geojson \
  --data-urlencode f=geojson --data-urlencode sortby=id --data-urlencode limit=100
cerulean_get api.source_type_catalog/items source-types.geojson \
  --data-urlencode f=geojson --data-urlencode sortby=id --data-urlencode limit=100
```

## Download every page

This loop saves each page of one query and follows the HTTP `next` link, which already carries every parameter. It needs the helper and `week` from [Quick start](#quick-start). Run it in an empty directory.

```sh
page=1
cerulean_get api.curated_slicks/items "page-$page.geojson" \
  --data-urlencode f=geojson --data-urlencode bbox=11,36,20,43 --data-urlencode "datetime=$week" \
  --data-urlencode sortby=id --data-urlencode limit=1000
while next=$(grep -io '<[^>]*>; rel="next"' "page-$page.geojson.headers"); do
  page=$((page + 1))
  next=${next#<}
  curl -fsS "${next%%>*}" --dump-header "page-$page.geojson.headers" \
    -o "page-$page.geojson" -w 'HTTP %{http_code} %{url_effective}\n' ||
    { echo "Page $page failed. Discard the download." >&2; break; }
done
python3 -c 'import glob, json
ids = [f["id"] for p in glob.glob("page-*.geojson") for f in json.load(open(p))["features"]]
print(len(ids), "rows,", len(set(ids)), "unique IDs")'
```

The two numbers must agree. See the [query rules](#query-rules) for totals and changing data.

## Search with a custom polygon

Replace `bbox` with a CQL2 `filter`. Write each pair as longitude then latitude in WGS84 degrees. Repeat the first pair to close the ring. The server returns whole slicks that touch or overlap the polygon.

```sh
day=2020-08-01T00:00:00Z/2020-08-02T00:00:00Z
cerulean_get api.curated_slicks/items triangle.geojson \
  --data-urlencode f=geojson --data-urlencode "datetime=$day" \
  --data-urlencode 'filter=S_INTERSECTS(geometry,POLYGON((48.7 28.1,49 28.1,48.7 28.4,48.7 28.1)))' \
  --data-urlencode sortby=id --data-urlencode limit=100
```

To use a GeoJSON polygon, pass the geometry as the second argument in a CQL2 JSON filter. This requests the same triangle.

```sh
cerulean_get api.curated_slicks/items triangle-json.geojson \
  --data-urlencode f=geojson --data-urlencode "datetime=$day" \
  --data-urlencode filter-lang=cql2-json \
  --data-urlencode 'filter={"op":"s_intersects","args":[{"property":"geometry"},{"type":"Polygon","coordinates":[[[48.7,28.1],[49,28.1],[48.7,28.4],[48.7,28.1]]]}]}' \
  --data-urlencode sortby=id --data-urlencode limit=100
```

For GET, aim for **8,000 bytes or less** for the complete encoded URL, including other parameters and room for pagination. This [HTTP compatibility target](https://www.rfc-editor.org/rfc/rfc9110.html#section-4.1) fits roughly **340 vertices in compact CQL2 text** or **250 in CQL2 JSON** for a single ring with positive two-digit coordinates at six decimal places. The repeated closing point takes space. More digits, negative signs and extra rings reduce the count.

Limits vary by client and server. A long URL can succeed and still lose the next-page header. Check the GeoJSON `links` array before stopping.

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
  --dump-header search-1.headers -o search-1.geojson
```

- `datetime` and `limit` are optional body fields. Results come in ascending `id` order. Use `datetime` only on collections with a time field. Add `&count=exact` to the initial URL for a total.
- **POST the same body to each next URL** in the HTTP `Link` header or GeoJSON `links` array. Keep the body with the URL to reproduce the search. Each page uses a short cursor or offset.
- Keep the JSON body within 5 MB (5,000,000 bytes). Use up to 50,000 WGS84 longitude and latitude pairs across all rings, including closing points.
- Each edge may span at most 180° of longitude. Add intermediate vertices along wider edges. Split polygons that cross the date line and avoid self-intersections.
- For larger outlines or to keep the exact boundary local, query the bounding box, retrieve [every page](#query-rules) of full geometries and intersect them locally. The box count can include slicks outside the polygon.

## Query rules

- V2 `/items` searches return HTTP 422 for unknown, repeated or empty filters. Match the collection’s field names exactly. Attribution keys (`utm_*` and `tag`) are exempt. Use `properties=` to omit all properties.
- Scope by time, [polygon](#search-with-a-custom-polygon), bbox or IDs. `bbox=west,south,east,north` uses WGS84 degrees and selects intersections without clipping. Split a box that crosses 180° into two boxes and deduplicate IDs. A slick that crosses 180° is stored split at the date line, and each part matches boxes and areas on its own side.
- `datetime` defaults to image time. For [refreshes](#refreshes), add `datetime-column=updated_at`. Use full UTC timestamps. With both endpoints provided, the start is included and the end is excluded. An open start (`../end`) includes the end instant. For a whole day, end at the following midnight. Use `sortby=-slick_timestamp,-id` for newest first.
- `filter` accepts CQL2 comparisons, `IN`, `AND` and `OR`. **Put parentheses around every group when you mix `AND` and `OR`.** Without them the filter returns the wrong rows with HTTP 200. For positive matches use `source_score > 0`. Keep verified-only pairs distinct. `IS NULL` and `IS NOT NULL` both work.
- `limit` defaults to 10 and tops out at 50,000. Start with 100. With the default `count=none`, GeoJSON reports `numberMatched: null`. For a total, repeat the original scope without a cursor using `count=exact`, `limit=1`, `bbox-only=true` and `properties=id`. Read `numberMatched`. A global count can time out. Keep geometry enabled for `bbox` queries. For small ID batches use `ids=`.
- `sortby` puts records without a value last for numeric fields, in both directions. A descending sort on a date or text field puts them first.
- For downloads keep ascending `id` order. Save each page separately and follow the HTTP `Link` with `rel="next"` in the saved headers. For numeric IDs it resumes after the last returned ID using `cursor`. Text IDs and other sorts use offsets. If the header lacks a next link, check GeoJSON `links` for `rel="next"` and follow its offset relative to any cursor. With `count=exact`, use the GeoJSON links. The API adds `id` to the end of every sort, so ties keep the same order across pages.
- Stop when there is no next link. Verify `numberReturned` against the features on each page. Keep both `cursor` and `offset` when both appear in a link. Pages do not share a snapshot. For reported totals reconcile unique IDs with the exact count. Equal totals can still hide a change in membership. If totals change, IDs repeat or any next link returns an empty page, discard the partial download and restart from the first page. A failed or incomplete request gives an unknown total.
- Use `f=geojson` explicitly to preserve features and nested IDs. V2 timestamps include a UTC offset. Use `f=csv` for flat exports. For a single row, use `/items?ids=123&f=csv`. The geometry column is EWKT, such as `SRID=4326;MULTIPOLYGON(...)`. Remove the `SRID=4326;` prefix for tools that expect WKT. The `/items/123` CSV route wraps geometry in tuple syntax. An empty CSV selection returns HTTP 204 with no body. Keep raw files separate from analysis. Check geometry format and record any conversion.
- Stop on 401 or 403. Correct malformed requests and parameters on 400 or 422. Check availability on 404. For a 504 query timeout, narrow the time or area or omit `count=exact` before retrying. Back off on 429, 502 or 503. Bound retries and report persistent failures.

## Recover a missing ID

If a saved ID disappears from `api.curated_slicks`, check that the deployment lists `api.raw_detections`. Query that ID directly. A missing raw record establishes only that it is unavailable. Keep the original evidence and retrieval time.

```sh
cerulean_get api.raw_detections/items audit.geojson \
  --data-urlencode ids=4111397 --data-urlencode f=geojson \
  --data-urlencode sortby=id --data-urlencode limit=100 \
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
| `low_source_score` | The best vessel, infrastructure or dark-vessel score is 0 or less, and no person verified such a match. |
| `missing_geometric_slick_potential` | There is no such score and no geometric potential. Check `vessel_analysis` for the vessel comparison. |
| `low_geometric_slick_potential` | There is no such score, and geometric potential is at most 0.8. |

Excluded detections have null source counts and IDs. Never infer an association from their scores. For a screening audit, scope the raw request by area and time and use `active=true` to exclude superseded runs. Count curated IDs separately.

A shared scene alone cannot establish succession. The raw view shows the current state of retained records, without prior versions or physically deleted rows.

## Refreshes

Treat a slick as provisional while its [`vessel_analysis`](#vessel-comparison) is `not_recorded`. Source matching and review can change the set of curated detections later too. Save `processing_git_tag` when available.

Raw detections, curated slicks and their current source matches share the detection’s `updated_at`. It advances after a human review, when a source match is added, rescored or removed, and when `vessel_analysis` changes. An old image can therefore have a recent update time. Creation times stay unchanged. Check [area versions](#named-areas) separately for boundary changes.

For detections that predate change tracking, `updated_at` is the latest recorded time of detection creation, slick review, match creation or source review, including inactive and rejected matches. Older rescoring, removals and deactivations may have left no timestamp.

**Saved polygon POST searches** require a full refresh. The [search endpoint](#post-a-detailed-polygon) rejects `ids`. Start at the original URL without a cursor or offset. POST the saved body to that URL and every next link. Rebuild the report and any saved matches from the complete result, checking matches as in step 4 below. Keep the previous report until the refresh succeeds.

**For a filtered GET report** use the following steps.

1. Record the UTC start of the initial full download. If your previous download had blank update times, refresh it in full once. Historical timestamps can predate your last sync.
2. Poll all pages of `api.raw_detections/items` with `datetime-column=updated_at`, `datetime=start/end`, `sortby=id` and `limit=1000`. Leave off the report filters so records leaving the selection remain visible. Start each UTC window before the previous successful end, for example by one hour. A transaction that commits later than this overlap can still be missed.
3. Rerun the saved `api.curated_slicks` query for changed `ids` in batches of 100, starting on the first page. Keep the original acquisition dates, area, source and other filters. Intersect with any original ID list. A slick can lose a vessel match and still have `is_curated=true`. Remove changed IDs absent from the complete filtered result and their matches. Insert or update the returned slicks.
4. For each returned slick, replace **all** its matches from `api.source_associations/items?slick_id=ID&sortby=id&limit=1000`, including an empty result. Check the total against `source_count` and each pair’s full `updated_at` against the slick’s. On a mismatch, missing pair timestamp or failed page, keep the previous copy and retry. Save the new copy and advance the window only after all checks pass.
5. Rerun the full report for rankings, moving date windows or changes to boundary versions or screening rules. Reclassifying records through a view leaves their historical timestamps intact. Periodically reconcile against a full download for hard deletes and vocabulary changes.

## Coverage context

Use `api.scene_inventory` for recorded Sentinel-1 footprints, including successful runs with zero detections. Filter by UTC acquisition start using `datetime`. Retrieve every page and retain full geometry.

```sh
cerulean_get api.scene_inventory/items scenes.geojson \
  --data-urlencode f=geojson --data-urlencode bbox=11,36,20,43 \
  --data-urlencode "datetime=$week" --data-urlencode sortby=id --data-urlencode limit=100
```

Each `scene_id` appears once with its latest attempt, ordered by inference start then run ID. On success, `raw_detection_count` counts all retained detections from that attempt and `curated_slick_count` counts those currently passing the screen. These are whole-scene totals. A zero is a valid count. Both counts are null for a failed, unfinished or absent attempt. A finished attempt has a `processed_at` time even if it failed. Use `filter=raw_detection_count IS NOT NULL` for successfully processed coverage.

Use `datetime-column=updated_at` with `datetime` to revisit scenes by the latest run time or tracked change to its detections. Reviews and matching can change curated totals after processing. Neither count establishes that source matching has finished. Check `vessel_analysis` on the slicks.

Cerulean records only a subset of acquisitions. A recorded footprint cannot establish usable conditions across the entire scene. Intersect footprints with a documented boundary, union overlaps in an equal-area projection and report the area fraction covered at least once. Include acquisition dates and gaps to both period boundaries. A bbox alone cannot establish named-area membership. Use the [map](computer-use.md) or a documented local boundary. Disclose missing coverage and the [limits of interpretation](methodology.md#coverage-context).
