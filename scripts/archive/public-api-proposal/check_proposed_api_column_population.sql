-- READ-ONLY AUDIT ONLY; not executed by Codex.
-- Run as a script. Returns ONE JSON value, avoiding a 200-row result limit.
-- Counts every requested base column in one scan per existing table. No values,
-- credentials, geometries, or reviewer identities are exported, only counts.
-- Includes retired infrastructure fields so their actual population is visible.
-- Missing pre/post-cleanup columns are reported separately, not treated as NULL.
-- The stored review flag is is_duplicate; event-fragment names are view aliases.
-- Base-table counts prove existence of data, not completeness of every filtered
-- API subset. JSON extractions are audited separately from their parent column.
-- Table scans are bounded by the transaction's statement and lock timeouts.
BEGIN READ ONLY;
SET LOCAL statement_timeout = '120s';
SET LOCAL lock_timeout = '2s';

WITH wanted(table_name, column_name, output_name, expression_sql) AS (
    VALUES
        ('aoi', 'ext_id', 'ext_id', 't.ext_id'),
        ('aoi', 'name', 'name', 't.name'),
        ('aoi_eez', 'sovereigns', 'sovereigns', 't.sovereigns'),
        ('aoi_mpa', 'desig', 'desig', 't.desig'),
        ('aoi_mpa', 'desig_type', 'desig_type', 't.desig_type'),
        ('aoi_mpa', 'mang_auth', 'mang_auth', 't.mang_auth'),
        ('aoi_mpa', 'parent_iso', 'parent_iso', 't.parent_iso'),
        ('aoi_mpa', 'status_yr', 'status_yr', 't.status_yr'),
        ('aoi_type', 'citation', 'citation', 't.citation'),
        ('aoi_type', 'long_name', 'long_name', 't.long_name'),
        ('aoi_type', 'properties', 'properties', 't.properties'),
        ('aoi_type', 'short_name', 'short_name', 't.short_name'),
        ('aoi_type', 'source_url', 'source_url', 't.source_url'),
        ('aoi_type', 'update_time', 'update_time', 't.update_time'),
        ('cls', 'description', 'description', 't.description'),
        ('cls', 'long_name', 'long_name', 't.long_name'),
        ('cls', 'short_name', 'short_name', 't.short_name'),
        ('hitl_slick', 'confidence', 'confidence', 't.confidence'),
        ('hitl_slick', 'is_duplicate', 'is_duplicate', 't.is_duplicate'),
        ('hitl_slick', 'update_time', 'update_time', 't.update_time'),
        ('model', 'name', 'name', 't.name'),
        ('model', 'type', 'type', 't.type'),
        ('orchestrator_run', 'dataset_versions', 'dataset_versions', 't.dataset_versions'),
        ('orchestrator_run', 'git_hash', 'git_hash', 't.git_hash'),
        ('orchestrator_run', 'git_tag', 'git_tag', 't.git_tag'),
        ('orchestrator_run', 'sea_ice_date', 'sea_ice_date', 't.sea_ice_date'),
        ('sentinel1_grd', 'scene_id', 'scene_id', 't.scene_id'),
        ('slick', 'area', 'area', 't.area'),
        ('slick', 'aspect_ratio_factor', 'aspect_ratio_factor', 't.aspect_ratio_factor'),
        ('slick', 'centroid', 'centroid', 't.centroid'),
        ('slick', 'cls', 'cls', 't.cls'),
        ('slick', 'create_time', 'create_time', 't.create_time'),
        ('slick', 'fill_factor', 'fill_factor', 't.fill_factor'),
        ('slick', 'geometric_slick_potential', 'geometric_slick_potential', 't.geometric_slick_potential'),
        ('slick', 'geometry', 'geometry', 't.geometry'),
        ('slick', 'id', 'id', 't.id'),
        ('slick', 'length', 'length', 't.length'),
        ('slick', 'perimeter', 'perimeter', 't.perimeter'),
        ('slick', 'polsby_popper', 'polsby_popper', 't.polsby_popper'),
        ('slick', 'slick_timestamp', 'slick_timestamp', 't.slick_timestamp'),
        ('slick_to_aoi', 'slick', 'slick', 't.slick'),
        ('slick_to_source', 'collated_score', 'collated_score', 't.collated_score'),
        ('slick_to_source', 'create_time', 'create_time', 't.create_time'),
        ('slick_to_source', 'git_hash', 'git_hash', 't.git_hash'),
        ('slick_to_source', 'git_tag', 'git_tag', 't.git_tag'),
        ('slick_to_source', 'hitl_confidence', 'hitl_confidence', 't.hitl_confidence'),
        ('slick_to_source', 'hitl_time', 'hitl_time', 't.hitl_time'),
        ('slick_to_source', 'hitl_verification', 'hitl_verification', 't.hitl_verification'),
        ('slick_to_source', 'rank', 'rank', 't.rank'),
        ('slick_to_source', 'slick', 'slick', 't.slick'),
        ('source', 'ext_id', 'ext_id', 't.ext_id'),
        ('source_dark', 'geometry', 'geometry', 't.geometry'),
        ('source_infra', 'ext_name', 'ext_name', 't.ext_name'),
        ('source_infra', 'geometry', 'geometry', 't.geometry'),
        ('source_infra', 'last_known_status', 'last_known_status', 't.last_known_status'),
        ('source_infra', 'mmsi', 'mmsi', 't.mmsi'),
        ('source_infra', 'operator', 'operator', 't.operator'),
        ('source_infra', 'orig_yr', 'orig_yr', 't.orig_yr'),
        ('source_infra', 'sovereign', 'sovereign', 't.sovereign'),
        ('source_type', 'citation', 'citation', 't.citation'),
        ('source_type', 'ext_id_name', 'ext_id_name', 't.ext_id_name'),
        ('source_type', 'long_name', 'long_name', 't.long_name'),
        ('source_type', 'short_name', 'short_name', 't.short_name'),
        ('aoi_type', 'properties', 'properties.dataset_version', 't.properties->>''dataset_version'''),
        ('aoi_type', 'properties', 'properties.slick_to_aoi_buffer_m', 't.properties->>''slick_to_aoi_buffer_m'''),
        ('orchestrator_run', 'dataset_versions', 'dataset_versions.aoi.any_resolved_id', 'CASE WHEN EXISTS (SELECT 1 FROM jsonb_each(COALESCE(t.dataset_versions->''aoi'', ''{}''::jsonb)) AS version(key, value) WHERE version.value->>''resolved_id'' IS NOT NULL) THEN 1 END')
),
available AS (
    SELECT w.*
    FROM wanted AS w
    JOIN pg_catalog.pg_namespace AS n ON n.nspname = 'public'
    JOIN pg_catalog.pg_class AS c
      ON c.relnamespace = n.oid AND c.relname = w.table_name
    JOIN pg_catalog.pg_attribute AS a
      ON a.attrelid = c.oid AND a.attname = w.column_name
     AND a.attnum > 0 AND NOT a.attisdropped
),
queries AS (
    SELECT table_name,
           format(
               'SELECT jsonb_build_object(''table'', %L, ''row_count'', COUNT(*), '
               '''nonnull_counts'', jsonb_build_object(%s)) AS audit '
               'FROM public.%I AS t',
               table_name,
               string_agg(format('%L, COUNT(%s)', output_name, expression_sql),
                          ', ' ORDER BY output_name),
               table_name
           ) AS query_sql
    FROM available
    GROUP BY table_name
),
counts AS MATERIALIZED (
    SELECT table_name,
           ((xpath('/table/row/audit/text()',
                    query_to_xml(query_sql, false, false, '')))[1])::text::jsonb
               AS audit
    FROM queries
)
SELECT jsonb_pretty(jsonb_build_object(
    'tables', (SELECT jsonb_agg(audit ORDER BY table_name) FROM counts),
    'entirely_null_columns', (
        SELECT COALESCE(jsonb_agg(c.table_name || '.' || entry.key
                                 ORDER BY c.table_name, entry.key), '[]'::jsonb)
        FROM counts AS c
        CROSS JOIN LATERAL jsonb_each_text(c.audit->'nonnull_counts') AS entry
        WHERE entry.value::bigint = 0
          AND (c.audit->>'row_count')::bigint > 0
    ),
    'empty_tables', (
        SELECT COALESCE(jsonb_agg(table_name ORDER BY table_name), '[]'::jsonb)
        FROM counts WHERE (audit->>'row_count')::bigint = 0
    ),
    'missing_columns', (
        SELECT COALESCE(jsonb_agg(w.table_name || '.' || w.output_name
                                 ORDER BY w.table_name, w.output_name), '[]'::jsonb)
        FROM wanted AS w
        WHERE NOT EXISTS (
            SELECT 1 FROM available AS a
            WHERE a.table_name = w.table_name AND a.output_name = w.output_name
        )
    )
)) AS api_column_population;

ROLLBACK;
