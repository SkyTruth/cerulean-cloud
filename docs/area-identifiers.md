# Which area ID should I use?

**Check `GET /collections/api.area_type_catalog/items` first.** Named areas can
arrive after the rest of API v2. If the list is empty, use a bounding box or a
[custom polygon](agent-skills/cerulean-investigation/references/api.md#search-with-a-custom-polygon).
Existing v1 queries and numeric map links remain separate.

## From a name to a saved search

1. Find a published area in `api.area_catalog`. Try `q=french&area_type=EEZ`
   for names or `q=france&area_type=EEZ` to include sovereigns on shared claims.
   Digits alone search exact provider values. Preserve leading zeros.
2. Save the full catalog `id`, including the type. For example, a search for
   `5677` can return `EEZ:5677`. Reopen it with
   `GET /collections/api.area_catalog/items/EEZ:5677`.
3. Pass that text as `area_id` on `api.curated_slicks`. Separate several catalog
   IDs with commas to find slicks touching any of them. Each slick appears once.
   If any ID is unavailable, the whole filter returns 422. Check the catalog
   before retrying. A retired catalog item returns 404.
4. Inspect `api.area_associations` by `slick_id` or one `area_id`. Each row
   represents a slick and public area. Use the two fields directly. The first
   colon in `123:MPA:2628` separates the slick from its area.

## A protected site with several parcels

Once `MPA` is published, search `q=2628&area_type=MPA` for the Great Barrier Reef.
Save **`MPA:2628`** to follow the entire site. A slick intersecting any parcel
qualifies, even outside the map viewport. Two parcel hits still yield one slick
and one public site association. Protection rules can differ between parcels.

`area_ids` on a curated slick is null before any type is published. Once types
are published, each gets a list. In `{"EEZ": [], "IHO": ["IHO:4279"]}` the slick
has no recorded EEZ match. MPA is unavailable. Neither tells you about satellite
coverage. The catalog's `area_url` can be null until the map supports the ID.

Keep the API environment, `area_version`, query, results and citation for each
report. When a type appears, disappears or changes version, refresh its catalog and matches,
even if no slick’s `updated_at` changed. A saved search follows the current
membership and boundaries. Use the dated release for historical analysis.

## For maintainers

API v2 creates three empty views. The shared-datasets migration replaces them
together after verifying publication permissions and complete evaluation coverage.

| View | Required input |
|---|---|
| `api.area_type_catalog` | Exactly one row per published type, including version, citation, provider schemes, matching method and buffer. |
| `api_private.areas` | One row per public area, including areas without slicks. Supply the text ID, type, name, provider identifiers, map URL and searchable names. |
| `api_private.area_links` | Eligible slick and public area pairs derived from the same release. The API collapses repeated parcel hits before counting and paging. |

Use Marine Regions `MRGID` for EEZ and IHO. For WDPA, group the complete release
by `SITE_ID`. Preserve the matched text `feature_id` for each parcel, asset slug,
pinned release, identity contract and evaluation method in Cloud. Follow the
shared-datasets manifest for parcel identity. Never infer it from a site number.

Require a unique, non-null `id` in both `api.area_type_catalog` and
`api_private.areas`. Reject duplicate IDs before switching releases.
Exclude private, user-owned and revoked data on every path. Switch versions,
catalogs and matches atomically. Preserve older evidence and retire discontinued
IDs. Review splits, mergers and returns before publishing. Never reuse an ID for
a different area.
