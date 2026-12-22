# Which area ID should I use?

**Save the `id` from Cerulean’s area catalog.** Use that number as `area_id` when
you ask for slicks. Save the API environment and `area_version` alongside it if
you plan to refresh a report. The same area can have a revised boundary next year.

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

## When a search returns several areas

“Mediterranean” finds the eastern and western basins. Choose either one or select
both. Several boundaries can also carry the same protected-site number. Four Great
Barrier Reef records share provider ID `2628`. A report covering all four should
save the four selected IDs, so that a new record with the same provider ID does not
change its scope.

## Identifiers in the API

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

## When a boundary changes

Keep the ID for a verified rename or revision and show the current name. On a
split or merger, review continuity before assigning IDs. If the original area
ceased to exist, retire its ID and ask users to choose replacements. A missing
catalog item returns 404. An unavailable ID in a slick filter returns 422, even
in a mixed list. Never silently broaden a saved search.

## For maintainers

These tables hold the current registry.

| Table or view | Contents |
| --- | --- |
| `public.aoi`, `public.aoi_eez`, `public.aoi_iho`, `public.aoi_mpa` | Boundaries, names, sovereigns and provider IDs. `aoi.type` links to `public.aoi_type`. |
| `public.aoi_chunks` | Pieces of each boundary, used for matching. `id` is the `aoi` key. |
| `public.slick_to_aoi` | One recorded intersection per slick and area. A trigger adds the matches for each new slick. |
| `api_private.area_identity` | The public ID of each area. `legacy_id` points to its current row in `public.aoi`. Keep the rows of retired areas and never reuse an ID. |
| `api_private.area_publication` | The published types and their `area_version`. |
| `api_private.unpublished_areas` | Public areas that have no public ID yet. |

### Add a public area

1. Insert the boundary in `public.aoi`, its row in `aoi_eez`, `aoi_iho` or
   `aoi_mpa`, and its pieces in `aoi_chunks`.
2. Check the list of waiting areas, then publish them.

   ```sql
   SELECT * FROM api_private.unpublished_areas;
   SELECT api_private.publish_new_areas();
   ```

The call gives each new area its public ID, matches the existing slicks and raises
`area_version` for the affected types in one step. The area appears in the API only
then. Areas of type `USER` and areas listed in `public.aoi_user` stay private.

### Replace a boundary and keep its public ID

Insert the new rows as in step 1 above. Do not publish them as a new area. Point the
existing public ID at the new row, match the existing slicks and raise the version
in one transaction. This example moves public area 224 to `aoi` row 9999.

```sql
BEGIN;
UPDATE api_private.area_identity SET legacy_id = 9999 WHERE id = 224;
INSERT INTO public.slick_to_aoi (slick, aoi)
SELECT DISTINCT s.id, c.id FROM public.aoi_chunks c
JOIN public.slick s ON ST_Intersects(s.geometry::geometry, c.geometry)
WHERE c.id = 9999
ON CONFLICT DO NOTHING;
UPDATE api_private.area_publication SET area_version = area_version::bigint + 1
WHERE area_type = 'EEZ';
COMMIT;
```
