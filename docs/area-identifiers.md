# Which area ID should I use?

**Save the `id` from Cerulean’s area catalog.** Use that number as `area_id` when
you ask for slicks. Save the API environment and `area_version` alongside it if
you plan to refresh a report. The same area can have a revised boundary next year.

This reference describes the v2 branch. The shared-datasets connection below is
planned for a later release. The public steps stay the same.

## From a name to a saved search

Suppose you have a Marine Regions reference for the French Exclusive Economic Zone.

1. **Find candidates.** Try one of these requests. The type is optional. Discover
   available codes with `GET /collections/api.area_type_catalog/items`.

   | What you know | Request |
   | --- | --- |
   | Part of the name | `GET /collections/api.area_catalog/items?q=french&area_type=EEZ` |
   | A sovereign, including a shared claim | `GET /collections/api.area_catalog/items?q=france&area_type=EEZ` |
   | Marine Regions ID 5677 | `GET /collections/api.area_catalog/items?q=5677&area_type=EEZ` |

   Text finds part of a current name or EEZ sovereign, ignoring case. Digits alone
   look for the exact provider value. `05677` and `5677` are different. Even an
   exact match can return several areas.
2. **Choose the area.** Check its name, type and `identifiers`. Copy the selected
   feature’s top-level `id`. In the examples below, replace `{area_id}` with that
   value. To reopen it, use `GET /collections/api.area_catalog/items/{area_id}`.
3. **Find the slicks.** Use `GET /collections/api.curated_slicks/items?area_id={area_id}`.
   To combine two selected areas, send `area_id={first},{second}`. A slick in both
   appears once. Add a date range for a particular reporting period.
4. **Explain a match.** Use `GET /collections/api.area_associations/items?slick_id={slick_id}`
   for the recorded links, one row per slick and area. You can also filter this
   collection by a single `area_id`. A missing link alone cannot establish that
   every slick was evaluated.

## The three things a search can show

| Concept | Example | What to select |
| --- | --- | --- |
| Search results | “Mediterranean” finds the eastern and western basins. | Choose either basin or explicitly select both. |
| A geographic feature | A map click identifies one feature in one release of one layer. | Resolve the clicked feature to its published Cerulean area. |
| An optional group | Several boundaries carry the same protected-site number. | Offer “Select all” only for a reviewed grouping. Show the members first. |

For example, four legacy Great Barrier Reef records share provider ID `2628`.
These are four candidates. A report covering all four should save the four
selected IDs. A new record with that same provider ID should not silently change
the report’s scope.

## Who uses each identifier?

### Public Cerulean API

| Value | Identifies | Where users see it |
| --- | --- | --- |
| `area_type` | A type such as `EEZ`, `IHO` or `MPA` | The `id` in `api.area_type_catalog` and the code on areas and associations. |
| `identifiers` | Named provider references, currently `MRGID` or `WDPAID` when available | The area catalog. Use a value in `q` and check the scheme in the result. |
| `area_id` | One persistent public area within that Cerulean environment | The `id` in `api.area_catalog`, the `area_id` on associations and the slick filter. |
| `area_ids` | All public area IDs grouped by type | On curated slicks, including matches outside the selected area filter. Filter with `area_id`. |
| `area_url` | Map view of the current boundary | In the area catalog. The link uses the map’s current AOI key and the previous year of images. |
| `area_version` | The published set of boundaries and matches for a type | All three area collections. Compare it for equality. When it changes, refresh that type’s catalog and saved matches, even if no slick’s `updated_at` changed. |
| `slick_id` | One detection | The `id` in `api.curated_slicks` and `slick_id` on associations. |
| Association `id` | One current pair, formatted as `slick_id:area_id` | The `id` in `api.area_associations`. Keep the version too for a dated report. |

### Shared-datasets and the map

These identifiers are available through the [upstream catalog](https://tiles.skytruth.org/_catalog/web/catalog.json),
authorized layer metadata or release manifests. Cerulean v2 clients need none of them.

| Value | Scope and purpose | Access and cautions |
| --- | --- | --- |
| Asset slug | Dataset family, e.g. `marine-regions-eez` | Catalog `slug`, metadata `asset_slug`. The backend maps the public type to the layer. |
| Release date, object generation, `resolved_id` | Pin a specific published file. A correction can replace an object under the same date. | The catalog points to a release. Cloud records the canonical FlatGeobuf URI and generation-bearing resolved ID, plus the manifest and metadata URIs and generations. `latest` moves. |
| `feature_id` | One geographic feature **within the asset and pinned release** | Join the PMTiles property to metadata and canonical geometry as case-sensitive text. Preserve `007`. Renderer IDs, tile fragments and row positions are unsuitable for this join. |
| Provider keys | Source-specific references to a site, piece or metadata record | Inspect the released properties. A provider key may be absent, shared or used to assign a different feature ID. |
| `identity.contract_id`, `strategy`, `assignment_key` | The history and rules used to assign feature IDs | Inspect the manifest before carrying a selection forward. A missing or changed contract requires independent evidence. Allocation counters and review references explain decisions. |
| `geometry_hash`, `properties_hash`, `source_value_hash` | Fingerprints of geometry, attributes or a translated field’s source value | Use the relevant metadata to check equivalence or freshness. Matching hashes alone do not establish that a public area continues. |

The string `5677` occurs as a **feature ID** in three separate releases checked
for this work. The EEZ layer gives the French Exclusive Economic Zone, the marine
protected area layer gives Pemba Channel Conservation Area, and the coral layer
gives NAVONOI. Only the first example uses `5677` as its Marine Regions ID.

| Dataset | Provider identity in the releases examined | Safe interpretation |
| --- | --- | --- |
| EEZ and IHO | `MRGID` supplied the feature ID. | Always retain the dataset and release. |
| Marine protected areas | Legacy `WDPAID` and `WDPA_PID` describe a site and its pieces. The December 2026 release uses `SITE_ID` and generates feature IDs using `SITE_PID`. | Site `2068` has pieces `2068_1` and `2068_2` with feature IDs `254` and `255`. Verify any correspondence to older records. |
| Coral reefs | The June 2026 release generates feature IDs from geometry and property hashes. | `METADATA_I` can describe thousands of reefs. Never use it to select a geographic region automatically. |

### Inside Cerulean Cloud and the frontend

| Value | Relationship | Who can use it |
| --- | --- | --- |
| Legacy `aoi_type.id` and `aoi.id` | Numeric row keys. `aoi.type` links to the type. Child tables use `aoi_id`. `slick_to_aoi.aoi` links a slick to that legacy row. | Existing UI filters, subscriptions, translations and v1 arrays such as `aoi_type_1_ids` use legacy keys. Resolve old links in that namespace. |
| `aoi.ext_id` | Imported provider value, sometimes repeated | Legacy backend and UI code. Never interpret it as a shared feature ID by default. |
| `aoi_user.aoi_id` | Account-owned area | Authorized personal workflows only. Exclude from public search, mappings and matches. |
| `api_private.area_identity.id` | The public area ID. Seeded from eligible `aoi.id` values. `legacy_id` is a replaceable, nullable pointer. | Cloud maintains the registry. v2 exposes the stable number only. Retain retired entries. |
| `api_private.area_publication` | The active type and its public version | Cloud maintains it. v2 exposes the type and version. |
| Planned `aoi_data.dataset.id` | Local definition key for pinned release, matching method and buffer | Backend only. `publication` selects the verified definition. The same release evaluated with two methods has two keys. |
| Planned mapping | Public area ID ↔ one or more reviewed `(dataset_id, feature_id)` pairs | Private backend lookup in both directions. Keep prior mappings for audit. |
| Planned evaluation and association keys | `(slick, dataset_id)` records completion. Adding `feature_id` identifies a positive match. | Cloud stores evidence privately. Zero links after completion means evaluated with zero matches. No evaluation means unknown. |

**A naming trap in the integration prototype.** For SQL consumers with access,
`public.slick_plus_2.aoi_ids` contains text **feature IDs** grouped by slug.
Read the matching release from `public.aoi_type_public.dataset_version`
(`resolved_id`), along with `manifest_generation` and `identity_contract`.
These values cannot be pasted into the v2 `area_id` filter. The public
`area_version` also accounts for changes to Cerulean’s matches.

**Frontend transition.** Existing `aoi_id` links need the legacy lookup. The
integration prototype also carries `aoi` and `aoi_type` in map state and sends
`aoi_slug` with `aoi_feature_id`. Resolve that pair against the **displayed release**
through the authorized UI backend. Drop the `aoi_ext_id` fallback. Save public
selections as Cerulean area IDs, resolve them back to current geometry when the
map opens, and ask the user to reload if the displayed release is stale.

## When a boundary changes

Keep the ID for a verified rename or revision and show the current name. On a
split or merger, review continuity before assigning IDs. If the original area
ceased to exist, retire its ID and ask users to choose replacements. A missing
catalog item returns 404. An unavailable ID in a slick filter returns 422, even
in a mixed list. Never silently broaden a saved search. Skip historical name
aliases until there is a demonstrated need for them.

See the [implementation handoff](shared-datasets-area-handoff.md), the
[upstream identity rules](https://github.com/SkyTruth/shared-datasets-1/blob/76671631ec130b07bbf15098bb3b24eb7636438b/docs/consumer-guide.md#how-a-release-decided-its-feature-ids)
and the [search and grouping helpers](https://github.com/SkyTruth/shared-datasets-1/blob/76671631ec130b07bbf15098bb3b24eb7636438b/api/typescript/README.md#search-feature-metadata).
