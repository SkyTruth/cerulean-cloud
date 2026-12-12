-- PROPOSAL ONLY: this file has not been applied to a database.
-- Assumes the public-field/external-ID cleanup and existing AOI metadata changes
-- are complete. Uses public base tables and the internal get_slick_subclses
-- helper; does not depend on slick_plus, slick_plus_2, or source_plus.
-- Creates the api schema and nine ordinary views, with no new stored columns.
-- Grants, TiPG registration/item-ID configuration, and migration wiring are
-- separate deployment work and are intentionally absent from this proposal.
-- The stored review flag is hitl_slick.is_duplicate; the view aliases it as
-- slick_hitl_is_event_fragment without requiring a stored-column rename.
--
-- api.detections is a database dependency only. It must remain absent
-- from the public TiPG table/function allowlists; a schema name alone does not
-- enforce API access. Current deployment allowlists are unchanged by this file.
-- The proposed public collection allowlist, when deploying this design, is:
--   api.classification_catalog, api.source_type_catalog, api.area_type_catalog,
--   api.area_catalog, api.source_catalog,
--   api.curated_slicks, api.source_associations,
--   api.area_associations.
-- Public detail/batch lookups must use api.curated_slicks. Broader partner
-- access to api.detections requires a future authenticated endpoint.
-- Full dataset_versions JSON stays in the unexposed detections view: it can
-- contain private AOI keys and storage locations. Public memberships expose
-- only their own public AOI's recorded resolved_id. The curated public
-- projection is deliberately explicit.
-- Scene IDs remain on detection records for traceability. Scene inventory and
-- processing history are outside this public monitoring API; an empty result
-- does not establish observation coverage or the absence of oil.
--
-- Draft selection policy:
--   * api.detections contains every active detection, including reviewed
--     not-oil, and is not a public collection.
--   * curated_slicks gives the latest expert review precedence over automatic
--     class, including automatic land/sea-ice exclusions; unreviewed detections
--     use the internal automatic class. The entire NOT_OIL subtree is excluded.
--   * AMBIGUOUS and event-fragment flags do not themselves exclude a detection;
--     the score gate below still applies. These are detection records, not
--     deduplicated spill events.
--   * source summaries and default source associations use active associations
--     with hitl_verification IS NOT FALSE, including reviewed-ambiguous ones.
--   * source_catalog includes only sources referenced by those public
--     associations. For VESSEL, source_ext_id is the text MMSI; vessel details
--     are resolved through GFW. These views do not read source_vessel metadata.
--     Infrastructure inventory dates, staff-only dark-vessel fields, and
--     natural-source geometry are omitted from the public source catalog.
--     Legacy infrastructure name/operator/sovereign/origin/status/MMSI fields
--     have no current producer and are omitted too; details belong in GFW.
--   * curated_slicks requires max_source_collated_score > 0. Only when that
--     maximum is NULL may slick_confidence (geometric slick potential) > 0.8
--     qualify it. A zero or negative source maximum cannot use the fallback.
--   * No machine-confidence or rank threshold is imposed here. Query-specific
--     source thresholds apply to that source's association row, never to the
--     detection-wide maximum.
--   * Public AOI types require read permission 'any', filter_toggle IS TRUE,
--     and a type other than USER. Public AOIs also require a non-null external
--     ID. No deprecated aoi.geometry is read.
--
-- Existing timestamp values retain their existing types and UTC convention.
-- Public source/area references use namespaced text external IDs. Only native
-- detection IDs appear as numeric public identifiers. Processing context is
-- exposed as provenance on detections, without a public processing-run resource.
-- Empty membership/source objects are {}, counts are zero, and missing reviews,
-- scores, and historical dataset-version metadata remain NULL.

CREATE SCHEMA IF NOT EXISTS api;

CREATE OR REPLACE VIEW api.classification_catalog AS
SELECT
    c.short_name,
    c.long_name AS name,
    c.description,
    parent.short_name AS parent_short_name
FROM public.cls AS c
LEFT JOIN public.cls AS parent ON parent.id = c.supercls;

CREATE OR REPLACE VIEW api.source_type_catalog AS
SELECT
    st.short_name,
    st.long_name,
    st.citation,
    st.ext_id_name
FROM public.source_type AS st;

-- Only curated public metadata is exposed, rather than the full configuration
-- JSON, which may contain private connection/configuration details.
CREATE OR REPLACE VIEW api.area_type_catalog AS
SELECT
    at.short_name,
    at.long_name,
    at.source_url,
    at.citation,
    at.update_time,
    at.properties->>'dataset_version' AS dataset_version,
    COALESCE(
        (at.properties->>'slick_to_aoi_buffer_m')::double precision,
        0.0
    ) AS slick_to_aoi_buffer_m
FROM public.aoi_type AS at
JOIN public.permission AS p ON p.id = at.read_perm
WHERE p.short_name = 'any'
  AND at.filter_toggle IS TRUE
  AND at.short_name <> 'USER';

-- Intended external key: (aoi_type, aoi_ext_id). The base schema does not enforce
-- its uniqueness: verify that key before configuring API item identifiers.
-- DISTINCT removes identical public duplicates; conflicting metadata is not
-- resolved by silently choosing an arbitrary internal AOI row.
CREATE OR REPLACE VIEW api.area_catalog AS
SELECT DISTINCT
    at.short_name AS aoi_type,
    a.ext_id AS aoi_ext_id,
    a.name AS aoi_name,
    eez.sovereigns,
    mpa.desig AS designation,
    mpa.desig_type AS designation_type,
    mpa.status_yr AS status_year,
    mpa.mang_auth AS management_authority,
    mpa.parent_iso
FROM public.aoi AS a
JOIN public.aoi_type AS at ON at.id = a.type
JOIN api.area_type_catalog AS public_type ON public_type.short_name = at.short_name
LEFT JOIN public.aoi_eez AS eez ON eez.aoi_id = a.id
LEFT JOIN public.aoi_mpa AS mpa ON mpa.aoi_id = a.id
WHERE a.ext_id IS NOT NULL;

-- One row per active detection. Review selection is performed once here and
-- reused by curated_slicks and source_associations. The automatic slick.cls is
-- projected only here, to distinguish LAND and SEA_ICE in uncurated detections.
-- Neither slick.hitl_cls nor slick.machine_confidence is projected.
-- slick_hitl_* describes the latest review of the slick itself; source_hitl_*
-- describes the review of a particular slick-to-source association.
--
-- Model, code, and input-dataset provenance comes from this detection's own
-- processing context. processing_git_hash/tag identify code, not model weights.
-- No current-run marker or source-analysis status is inferred.
--
-- Separate correlated source and AOI aggregates avoid cross-multiplying those
-- relationships. IDs are distinct, sorted text values under stable type keys.
CREATE OR REPLACE VIEW api.detections AS
SELECT
    s.id,
    s.cls,
    s.slick_timestamp,
    s.geometry::geometry(MultiPolygon, 4326) AS geometry,
    s.create_time AS created_at,
    scene.scene_id,
    m.name AS model_name,
    m.type AS model_type,
    r.git_hash AS processing_git_hash,
    r.git_tag AS processing_git_tag,
    r.sea_ice_date,
    r.dataset_versions,
    s.area AS area_m2,
    s.length AS length_m,
    s.perimeter AS perimeter_m,
    s.centroid::geometry(Point, 4326) AS centroid,
    s.polsby_popper,
    s.fill_factor,
    s.aspect_ratio_factor,
    s.geometric_slick_potential AS slick_confidence,
    review_class.short_name AS slick_hitl_cls_short_name,
    review_class.long_name AS slick_hitl_cls_name,
    latest_review.update_time AS slick_hitl_review_time,
    latest_review.confidence AS slick_hitl_review_confidence,
    latest_review.is_event_fragment AS slick_hitl_is_event_fragment,
    sources.source_count,
    sources.verified_source_count,
    sources.max_source_collated_score,
    sources.source_ids,
    areas.aoi_ids,
    'https://cerulean.skytruth.org/slicks/' || s.id::text
        || '?slick_id=' || s.id::text
        || '&utm_source=cerulean_api&utm_medium=referral&utm_campaign=slick_details'
        AS slick_url
FROM public.slick AS s
JOIN public.orchestrator_run AS r ON r.id = s.orchestrator_run
JOIN public.model AS m ON m.id = r.model
LEFT JOIN public.sentinel1_grd AS scene ON scene.id = r.sentinel1_grd
LEFT JOIN LATERAL (
    SELECT
        hs.cls,
        hs.update_time,
        hs.confidence,
        hs.is_duplicate AS is_event_fragment
    FROM public.hitl_slick AS hs
    WHERE hs.slick = s.id
    ORDER BY hs.update_time DESC, hs.id DESC
    LIMIT 1
) AS latest_review ON TRUE
LEFT JOIN public.cls AS review_class ON review_class.id = latest_review.cls
CROSS JOIN LATERAL (
    SELECT
        COALESCE(SUM(by_type.source_count), 0)::bigint AS source_count,
        COALESCE(SUM(by_type.verified_source_count), 0)::bigint
            AS verified_source_count,
        MAX(by_type.max_source_collated_score) AS max_source_collated_score,
        COALESCE(
            jsonb_object_agg(by_type.source_type, by_type.source_ext_ids),
            '{}'::jsonb
        ) AS source_ids
    FROM (
        SELECT
            st.short_name AS source_type,
            COUNT(*) AS source_count,
            COUNT(*) FILTER (WHERE sts.hitl_verification IS TRUE)
                AS verified_source_count,
            MAX(sts.collated_score) AS max_source_collated_score,
            jsonb_agg(DISTINCT src.ext_id ORDER BY src.ext_id) AS source_ext_ids
        FROM public.slick_to_source AS sts
        JOIN public.source AS src ON src.id = sts.source
        JOIN public.source_type AS st ON st.id = src.type
        WHERE sts.slick = s.id
          AND sts.active
          AND sts.hitl_verification IS NOT FALSE
        GROUP BY st.short_name
    ) AS by_type
) AS sources
CROSS JOIN LATERAL (
    SELECT COALESCE(
        jsonb_object_agg(by_type.aoi_type, by_type.aoi_ext_ids),
        '{}'::jsonb
    ) AS aoi_ids
    FROM (
        SELECT
            at.short_name AS aoi_type,
            jsonb_agg(DISTINCT a.ext_id ORDER BY a.ext_id) AS aoi_ext_ids
        FROM public.slick_to_aoi AS sta
        JOIN public.aoi AS a ON a.id = sta.aoi
        JOIN public.aoi_type AS at ON at.id = a.type
        JOIN api.area_type_catalog AS public_type
            ON public_type.short_name = at.short_name
        WHERE sta.slick = s.id
          AND a.ext_id IS NOT NULL
        GROUP BY at.short_name
    ) AS by_type
) AS areas
WHERE s.active;

-- Explicit public detection projection, restricted to the draft default policy.
-- Full processing dataset_versions stays in the unexposed api.detections.
-- NOT_OIL is resolved by stable name; the existing internal recursive helper
-- includes every descendant. The expert review wins even over LAND/SEA_ICE.
-- AMBIGUOUS and event-fragment records must also pass the score gate. NULL
-- maximum means no eligible source score, not a known source-analysis status.
-- Expert classification precedence applies to the not-oil exclusion; this
-- score gate has no additional expert-review or verified-source bypass.
CREATE OR REPLACE VIEW api.curated_slicks AS
WITH not_oil_classes AS (
    SELECT subtree.id, subtree.short_name
    FROM public.cls AS root
    CROSS JOIN LATERAL public.get_slick_subclses(root.id) AS subtree
    WHERE root.short_name = 'NOT_OIL'
)
SELECT
    d.id,
    d.slick_timestamp,
    d.geometry,
    d.created_at,
    d.scene_id,
    d.processing_git_tag,
    d.sea_ice_date,
    d.area_m2,
    d.length_m,
    d.perimeter_m,
    d.centroid,
    d.polsby_popper,
    d.fill_factor,
    d.aspect_ratio_factor,
    d.slick_confidence,
    d.slick_hitl_cls_short_name,
    d.slick_hitl_cls_name,
    d.slick_hitl_review_time,
    d.slick_hitl_review_confidence,
    d.slick_hitl_is_event_fragment,
    d.source_count,
    d.verified_source_count,
    d.max_source_collated_score,
    d.source_ids,
    d.aoi_ids,
    d.slick_url
FROM api.detections AS d
WHERE NOT EXISTS (
    SELECT 1
    FROM not_oil_classes AS excluded
    WHERE excluded.short_name = d.slick_hitl_cls_short_name
       OR (d.slick_hitl_review_time IS NULL AND excluded.id = d.cls)
)
AND (
    d.max_source_collated_score > 0
    OR (
        d.max_source_collated_score IS NULL
        AND d.slick_confidence > 0.8
    )
);

-- Default candidates only: active, non-rejected associations of curated slicks.
-- External key: (slick_id, source_type, source_ext_id). Geometry is the slick
-- polygon, not a source location or the matching-evidence geometry.
-- association_created_at is the original association creation time; scoring
-- upserts do not make it a reliable latest-scoring timestamp.
-- Descriptive source metadata is resolved through GFW. For VESSEL, source_ext_id
-- is the MMSI as text; no legacy source-name lookup is performed here.
CREATE OR REPLACE VIEW api.source_associations AS
SELECT
    sts.slick AS slick_id,
    st.short_name AS source_type,
    src.ext_id AS source_ext_id,
    sts.rank AS source_rank,
    sts.collated_score AS source_collated_score,
    sts.create_time AS association_created_at,
    sts.hitl_verification AS source_hitl_verification,
    sts.hitl_time AS source_hitl_review_time,
    sts.hitl_confidence AS source_hitl_review_confidence,
    sts.git_hash,
    sts.git_tag,
    d.slick_timestamp,
    d.scene_id,
    d.geometry,
    d.area_m2,
    d.slick_confidence,
    d.slick_hitl_cls_short_name,
    d.slick_hitl_cls_name,
    d.slick_hitl_review_time,
    d.slick_hitl_is_event_fragment,
    d.slick_url
FROM public.slick_to_source AS sts
JOIN api.curated_slicks AS d ON d.id = sts.slick
JOIN public.source AS src ON src.id = sts.source
JOIN public.source_type AS st ON st.id = src.type
WHERE sts.active
  AND sts.hitl_verification IS NOT FALSE;

-- External key: (source_type, source_ext_id). Only sources referenced by the
-- public curated association view are discoverable. EXISTS preserves one row
-- per source regardless of how many public associations reference it.
--
-- VESSEL rows expose identity only: source_ext_id is the MMSI as text, and
-- geometry is NULL. Only infrastructure/dark-vessel point geometry accompanies
-- identity. Legacy infrastructure descriptive attributes have no current
-- producer. Natural-source geometry, infrastructure inventory dates, and
-- staff-only dark-vessel fields are omitted.
CREATE OR REPLACE VIEW api.source_catalog AS
SELECT
    st.short_name AS source_type,
    src.ext_id AS source_ext_id,
    COALESCE(infra.geometry, dark.geometry)::geometry(Point, 4326) AS geometry
FROM public.source AS src
JOIN public.source_type AS st ON st.id = src.type
LEFT JOIN public.source_infra AS infra ON infra.source_id = src.id
LEFT JOIN public.source_dark AS dark ON dark.source_id = src.id
WHERE EXISTS (
    SELECT 1
    FROM api.source_associations AS association
    WHERE association.source_type = st.short_name
      AND association.source_ext_id = src.ext_id
);

-- Public area associations are restricted to the curated slick collection.
-- This must not expose polygons or IDs from the full uncurated detection set.
-- Intended key: (slick_id, aoi_type, aoi_ext_id), subject to the AOI uniqueness
-- caveat above. Repeated identical public memberships are collapsed.
-- Geometry and area belong to the detection. No overlap fraction is inferred.
-- The version is run-recorded history, not the area's current configured version.
CREATE OR REPLACE VIEW api.area_associations AS
SELECT DISTINCT
    sta.slick AS slick_id,
    at.short_name AS aoi_type,
    a.ext_id AS aoi_ext_id,
    a.name AS aoi_name,
    d.slick_timestamp,
    d.geometry,
    d.area_m2,
    r.dataset_versions->'aoi'->at.short_name->>'resolved_id' AS aoi_dataset_version
FROM public.slick_to_aoi AS sta
JOIN api.curated_slicks AS d ON d.id = sta.slick
JOIN public.slick AS s ON s.id = d.id
JOIN public.orchestrator_run AS r ON r.id = s.orchestrator_run
JOIN public.aoi AS a ON a.id = sta.aoi
JOIN public.aoi_type AS at ON at.id = a.type
JOIN api.area_type_catalog AS public_type ON public_type.short_name = at.short_name
WHERE a.ext_id IS NOT NULL;
