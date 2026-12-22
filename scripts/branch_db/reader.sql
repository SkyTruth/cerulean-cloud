-- Run as the database owner on the source database only, after creating the
-- non-inheriting login. No membership in cloudsqlsuperuser or pg_read_all_data.
ALTER ROLE cerulean_snapshot_reader SET default_transaction_read_only = on;
GRANT USAGE ON SCHEMA public TO cerulean_snapshot_reader;
GRANT SELECT ON
    alembic_version, aoi_type, cls, frequency, permission, source_type,
    supported_locale, layer, model, tag, cls_i18n, tag_i18n, aoi_type_i18n,
    source_type_i18n, frequency_i18n, permission_i18n, layer_i18n,
    trigger, sentinel1_grd, orchestrator_run, slick, source, source_vessel, source_dark,
    source_infra, source_to_tag, hitl_request, hitl_slick,
    slick_to_source
TO cerulean_snapshot_reader;

DO $$ BEGIN
    EXECUTE format('GRANT CONNECT ON DATABASE %I TO cerulean_snapshot_reader', current_database());
    IF to_regclass('public.source_natural') IS NOT NULL THEN
        GRANT SELECT ON public.source_natural TO cerulean_snapshot_reader;
    END IF;
    IF to_regclass('public.asa_backfill_receipt_20261120_pre2023') IS NOT NULL THEN
        GRANT SELECT ON public.asa_backfill_receipt_20261120_pre2023 TO cerulean_snapshot_reader;
    END IF;
    IF to_regnamespace('api') IS NOT NULL THEN
        GRANT USAGE ON SCHEMA api, api_private TO cerulean_snapshot_reader;
        -- pg_dump locks the table for schema review. Revision rows stay on PROD.
        IF to_regclass('api_private.detection_version') IS NOT NULL THEN
            GRANT SELECT ON api_private.detection_version TO cerulean_snapshot_reader;
        END IF;
        IF to_regclass('api_private.area_identity') IS NOT NULL THEN
            GRANT SELECT ON api_private.area_identity, api_private.area_publication TO cerulean_snapshot_reader;
        END IF;
    END IF;
END $$;

-- pg_dump --schema-only takes ACCESS SHARE locks even on empty/excluded data.
GRANT SELECT ON aoi, aoi_chunks, aoi_eez, aoi_iho, aoi_mpa, aoi_i18n, slick_to_aoi,
    aoi_user, users, filter, subscription, verifications, accounts, sessions,
    historical_run TO cerulean_snapshot_reader;
