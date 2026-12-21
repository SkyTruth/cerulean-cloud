# Keep Cerulean’s public area API stable through the shared-datasets transition

Work on **Cerulean Cloud’s shared-datasets integration branch**. API v2 ships
first on legacy AOIs. Integrate behind its existing URLs so a partner’s saved
area ID, report and map link still work after cutover. Keep the UAT hold in
place. Use local fixtures and disposable databases. Do not deploy or run a
production backfill.

Read `docs/public_aoi_associations.md` on your branch and the v2 area migrations
`d924ccf6b031` and `3a8e9d6f204b`. Reconcile with the actual deployed Alembic head.
Never edit a stamped revision. No new public endpoint, shared-datasets
artifact or dataset-specific API column is needed.

## Preserve the public contract

* Discover available types through `api.area_type_catalog`. Keep numeric
  `api.area_catalog.id` as the value clients pass to `area_id`. A search finds
  candidates. Only the selected IDs determine the report’s scope.
* Keep `q` trimmed. Digits alone match exact provider values as text, preserving
  leading zeros. Other text matches literal case-insensitive substrings of
  current names and EEZ sovereigns, plus exact provider values. Allow one
  optional `area_type`. Update `identifier_names` with the provider schemes
  present in the release. Keep `match_method` and `buffer_m` on the type.
* Keep `area_url` usable in the map and `area_ids` on each curated slick
  consistent with all its published associations, even on filtered pages.
* Keep `api.curated_slicks/items?area_id=A,B` a union with each slick counted
  once. When `source_type` and `source_ext_id` are supplied, require a public
  match to that source as well. Preserve paging, dates, spatial filters and
  exact counts. Return one `api.area_associations` row per curated slick and
  public area with the existing `slick_id:area_id` key. Keep the current
  intersection semantics. A buffered match alone cannot satisfy an intersection
  filter.

## Implement in this order

1. **Protect saved IDs.** Keep `api_private.area_identity` and its retired rows.
   Add a private mapping keyed by `(area_id, dataset_id, feature_id)` with a
   reverse lookup. Preserve prior releases and review ambiguous mappings. One
   area may cover several verified pieces. Use the pinned asset, generation,
   identity contract and matching policy. Preserve feature IDs as text. Never
   infer continuity from a repeated number, name, hash or `aoi.ext_id`. Keep a
   verified rename’s ID. Retire discontinued areas without recycling their IDs.
   Flag splits, mergers and returning features for review. Skip historical
   aliases and automatic group expansion.
2. **Fix metadata ingestion.** [Shared-datasets #441](https://github.com/SkyTruth/shared-datasets-1/pull/441)
   supplies TypeScript helpers over the existing sidecar. Search returns
   features. Optional grouping collects all members of a chosen field. Keep
   Cloud’s small rebuildable projection of names, search terms and provider
   IDs for all published features, including unmatched ones. Avoid copying
   geometry or whole sidecars into SQL. In `aoi_catalog.py:project_features`,
   normalize strings and descriptors such as `{"field":"GEONAME"}` before
   indexing properties. Passing the descriptor to `values.get` raises
   `TypeError`. Support empty hints and configured fields. For EEZ include
   `GEONAME`, `SOVEREIGN1`, `SOVEREIGN2` and `SOVEREIGN3` in name search and
   keep `MRGID` exact. Correct the consumer skill’s WDPA guidance.
   `SITE_ID` can group several features. The December 2026 release generates
   `feature_id` using `SITE_PID`.
3. **Use one publication decision.** The legacy v2 views can still serve a
   disabled type. Route `api.area_type_catalog`, `api_private.areas`,
   `api_private.area_search_terms` and `api_private.area_matches` through the
   same eligible `aoi_data.public_datasets` release. Enforce public, active,
   enabled, approved method and buffer, `read_perm=any`, valid verification
   within 15 minutes and exclusion of USER and user-owned areas. Check direct
   IDs, exports, cached responses and slick filters too. Withdraw on revocation
   or expiry with no stale fallback.
4. **Switch complete releases together.** Stage candidates separately from the
   current publication. The current `aoi_data.feature` FK points at the published
   definition, so plan how to validate candidates before promotion. Re-evaluate
   historical and incoming slicks against the pinned geometry. Record completed
   zeroes separately from pending or failed work. Deduplicate piece matches.
   Check completeness and reconcile differences before atomically switching
   the catalog, search terms and matches and advancing the type’s `area_version`.
   AOI-only updates must leave detection revisions alone. Prevent late jobs
   from promoting stale results.
5. **Bridge before cleanup.** Rehearse upgrading a populated v2 database.
   Replace dependencies on legacy AOI children before `4d8b6f4e6d2a`. Preserve
   `api.raw_detections.sea_ice_date` and the detection trigger using the
   reconciled JSONB date before dropping `orchestrator_run.sea_ice_date`.
   Use the bridge SQL in the integration plan. Avoid `CASCADE`. Update the
   TEST snapshot allowlist, grants, sampling, and restore order in
   `scripts/branch_db` for the actual schemas, views and remaining columns.
6. **Coordinate the UI.** Preserve legacy `aoi_id` links and subscriptions.
   Resolve the displayed layer’s release, slug and text feature ID to stable
   public IDs through the authorized UI backend and support the reverse
   lookup. Remove the `aoi_ext_id` fallback. Preserve private filters. Key
   caches by release and access scope. Ask for reselection on ambiguity.
   Hand UI changes to the UI owner if they fall outside your checkout.

## Retire API v1 separately from the destructive AOI migration

**February 15, 2027** is the deprecation date for the public v1 collections,
including `public.slick_plus`, `public.source_plus` and all five functions
below. Keep the endpoints available during deprecation. Direct consumers to
the [v2 migration guide](agent-skills/cerulean-investigation/references/legacy-v1.md).

**After February 15**, remove the v1 collections and functions from the public
TiPG allowlists once consumers have migrated. Follow the
[v1 retirement checklist](agent-skills/README.md#retiring-v1) for the contract
and documentation. No removal date is set.

* In a separate cleanup revision, drop `public.get_slicks_by_aoi`,
  `public.get_slicks_by_source` and `public.get_slicks_by_aoi_or_source` before
  dropping the legacy views they use. Check remaining SQL dependencies first.
* Keep `public.get_slick_subclses` for UI queries and `public.slick_history`
  for internal investigations. Keep the underlying application tables.

## Prove it before proposing cutover

Run the same TiPG requests before and after moving a fixture to new feature
IDs. Compare response fields, selected IDs, pairs, counts and pages. Include
`q=french`, `q=france` on a shared claim, `q=mediterranean&area_type=IHO`,
`q=5677` vs `05677`, and `q=2628` with multiple exact hits and an unrelated
name containing those digits. Cover `007`, reused IDs across layers, a renamed
area, a multipart area, a retired ID (404 item, 422 filter including a mixed
list), expired access, private areas and a concurrent refresh.

Verify TEST snapshot round trips before and after cleanup using the restricted
login. Demonstrate that AOI changes leave slick revisions intact and a real
sea-ice date change advances them. Report the migration order, test results,
unresolved mappings, real coverage gaps and rollback procedure. Stop short of
cutover if coverage, permissions or identity remain uncertain.
