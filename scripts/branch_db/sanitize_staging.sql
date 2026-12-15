-- Run with psql -X in a fresh session. Preview by default. Apply only on
-- an isolated, socket-only copy with -v apply=true -v tile_endpoint=...
\set ON_ERROR_STOP on
\set VERBOSITY terse
\if :{?apply}
BEGIN;
CREATE TEMP TABLE sanitize_request ON COMMIT DROP AS
    SELECT :'apply'::boolean AS confirmed, :'tile_endpoint'::text AS tile_endpoint;
\else
BEGIN READ ONLY;
\endif

DO $sanitize$
DECLARE
    apply_changes boolean;
    endpoint text;
    tile_prefix text;
    target CONSTANT text := 'cerulean-cloud-staging-database';
    tile_suffix CONSTANT text := '&bands=vv&scale=1&rescale=0,255';
    staff_ids bigint[];
    private_aois bigint[];
    private_tags bigint[];
    translation_table text;
    layout text;
BEGIN
    IF current_database() <> target OR current_user <> target OR session_user <> target THEN
        RAISE EXCEPTION 'Refusing to run outside the named STAGING database and STAGING login';
    END IF;
    PERFORM pg_catalog.set_config('search_path', 'pg_catalog, public, pg_temp', true);
    PERFORM pg_catalog.set_config('lock_timeout', '5s', true);
    IF (SELECT version_num FROM public.alembic_version) IS DISTINCT FROM '9c73b5c1d2e4' THEN
        RAISE EXCEPTION 'Unexpected schema revision. Review the sanitizer against the new schema.';
    END IF;
    IF EXISTS (
        SELECT FROM pg_namespace
        WHERE nspname NOT IN ('pg_catalog','pg_toast','information_schema','public')
          AND nspname !~ '^pg_(toast_)?temp_[0-9]+$'
    ) THEN
        RAISE EXCEPTION 'Unexpected database schema';
    END IF;

    apply_changes := to_regclass('pg_temp.sanitize_request') IS NOT NULL;
    IF apply_changes THEN
        SELECT confirmed, tile_endpoint INTO STRICT apply_changes, endpoint
            FROM pg_temp.sanitize_request;
        IF apply_changes IS NOT TRUE OR endpoint IS NULL OR inet_server_addr() IS NOT NULL
           OR current_setting('listen_addresses') <> '' OR
           endpoint !~ '^https://[a-z0-9]+[.]execute-api[.]eu-central-1[.]amazonaws[.]com$' THEN
            RAISE EXCEPTION 'Invalid sanitizer request';
        END IF;
        tile_prefix := endpoint || '/tiles/WebMercatorQuad/{z}/{x}/{y}?scene_id=';

        -- Block concurrent writes while deriving the keep lists and sanitizing.
        LOCK TABLE trigger, users, accounts, sessions, verifications, subscription, filter,
            historical_run, hitl_request, hitl_slick, slick, slick_to_source,
            aoi, aoi_type, aoi_user, aoi_chunks, aoi_eez, aoi_mpa, aoi_iho, slick_to_aoi,
            tag, source_to_tag, layer, model, orchestrator_run, sentinel1_grd,
            aoi_i18n, aoi_type_i18n, cls_i18n, frequency_i18n, layer_i18n,
            permission_i18n, source_type_i18n, tag_i18n
            IN SHARE ROW EXCLUSIVE MODE;
    END IF;

    -- Pin the public table/column inventory too. A new private column can
    -- appear without an Alembic revision. Review the DDL before changing either hash.
    SELECT encode(sha256(convert_to(jsonb_agg(ARRAY[c.relname, a.attname]
               ORDER BY c.relname COLLATE "C", a.attname COLLATE "C")::text, 'UTF8')), 'hex')
      INTO layout
      FROM pg_class c JOIN pg_attribute a ON a.attrelid = c.oid
     WHERE c.relnamespace = 'public'::regnamespace AND c.relkind IN ('r','p','m','f')
       AND a.attnum > 0 AND NOT a.attisdropped;
    IF layout IS NULL OR layout NOT IN (
        '652f90945fb969a488fe09f1b742c0d36bcfccfc574accef7bed04550fa71798', -- fresh
        'ae702a93b818a9ae9fbe06d8895cd024ac25c33ee7e76ae03c1f225949c97eee'  -- PROD fixture
    ) THEN
        RAISE EXCEPTION 'Unexpected public schema. Review tables and columns.';
    END IF;
    IF to_regclass('public.asa_backfill_receipt_20261120_pre2023') IS NOT NULL THEN
        IF EXISTS (SELECT FROM public.asa_backfill_receipt_20261120_pre2023) THEN
            RAISE EXCEPTION 'Unreviewed backfill metadata';
        END IF;
    END IF;
    IF NOT EXISTS (
        SELECT FROM pg_trigger WHERE tgrelid = 'public.source_to_tag'::regclass
          AND tgname = 'source_to_tag_sync_exc_state_delete' AND tgenabled = 'O'
          AND tgtype = 9 AND tgqual IS NULL  -- AFTER DELETE FOR EACH ROW, no condition
          AND tgfoid = 'public.sync_exc_tag_to_slick_to_source()'::regprocedure
    ) THEN
        RAISE EXCEPTION 'Unexpected EXC trigger state';
    END IF;

    staff_ids := ARRAY(SELECT id FROM users WHERE email ~* '^[^@[:space:]]+@skytruth[.]org$');
    -- Classify ownership before deleting aoi_user, including user-owned reference AOIs.
    private_aois := ARRAY(
        SELECT a.id FROM aoi a
        WHERE NOT EXISTS (SELECT FROM aoi_type t WHERE t.id = a.type AND t.short_name IN ('EEZ','IHO','MPA'))
           OR EXISTS (SELECT FROM aoi_user u WHERE u.aoi_id = a.id)
    );
    private_tags := ARRAY(SELECT id FROM tag WHERE public IS NOT TRUE);

    IF EXISTS (SELECT FROM sentinel1_grd WHERE scene_id IS NULL OR scene_id !~ '^[A-Za-z0-9_]+$') THEN
        RAISE EXCEPTION 'Unexpected scene IDs';
    END IF;
    IF NOT apply_changes THEN
        RAISE NOTICE 'PREVIEW ONLY. Keep % staff. Remove % users, % sessions, % private AOIs and % private tags.',
            cardinality(staff_ids), (SELECT count(*) FROM users WHERE id <> ALL(staff_ids)),
            (SELECT count(*) FROM sessions), cardinality(private_aois), cardinality(private_tags);
        RETURN;
    END IF;

    DELETE FROM sessions;
    DELETE FROM accounts;
    DELETE FROM verifications;
    DELETE FROM subscription;
    DELETE FROM filter;
    DELETE FROM historical_run;  -- CLI arguments, job geometry and error text

    DELETE FROM hitl_request WHERE "user" <> ALL(staff_ids);
    DELETE FROM hitl_slick WHERE "user" <> ALL(staff_ids);
    UPDATE hitl_request SET escalation = NULL WHERE escalation IS NOT NULL;
    UPDATE slick SET notes = NULL WHERE notes IS NOT NULL;
    UPDATE slick_to_source
       SET hitl_notes = NULL,
           hitl_user = CASE WHEN hitl_user = ANY(staff_ids) THEN hitl_user END
     WHERE hitl_notes IS NOT NULL OR hitl_user <> ALL(staff_ids);

    IF cardinality(private_aois) > 0 THEN
        DELETE FROM slick_to_aoi WHERE aoi = ANY(private_aois);
        DELETE FROM aoi_chunks WHERE id = ANY(private_aois);
        DELETE FROM aoi_i18n WHERE aoi_id = ANY(private_aois);
        DELETE FROM aoi_eez WHERE aoi_id = ANY(private_aois);
        DELETE FROM aoi_iho WHERE aoi_id = ANY(private_aois);
        DELETE FROM aoi_mpa WHERE aoi_id = ANY(private_aois);
        DELETE FROM aoi_user WHERE aoi_id = ANY(private_aois);
        DELETE FROM aoi WHERE id = ANY(private_aois);
    END IF;

    IF cardinality(private_tags) > 0 THEN
        -- Removing the private 'exc' tag normally reactivates source matches.
        -- Suppress just that side effect. Keep all FK checks and the trigger table intact.
        ALTER TABLE source_to_tag DISABLE TRIGGER source_to_tag_sync_exc_state_delete;
        DELETE FROM source_to_tag WHERE tag = ANY(private_tags);
        ALTER TABLE source_to_tag ENABLE TRIGGER source_to_tag_sync_exc_state_delete;
        DELETE FROM tag_i18n WHERE tag_id = ANY(private_tags);
        DELETE FROM tag WHERE id = ANY(private_tags);
    END IF;
    UPDATE tag SET owner = NULL WHERE owner IS NOT NULL;
    FOREACH translation_table IN ARRAY ARRAY[
        'aoi_i18n','aoi_type_i18n','cls_i18n','frequency_i18n','layer_i18n',
        'permission_i18n','source_type_i18n','tag_i18n'
    ] LOOP
        EXECUTE format('DELETE FROM public.%I WHERE status IS DISTINCT FROM ''published''', translation_table);
        EXECUTE format('UPDATE public.%I SET updated_by = NULL WHERE updated_by IS NOT NULL', translation_table);
    END LOOP;

    DELETE FROM users WHERE id <> ALL(staff_ids);
    UPDATE users SET
        role = CASE WHEN "emailVerified" AND banned IS NOT TRUE THEN 'admin' ELSE 'user' END,
        name = NULL, image = NULL, "emailConsent" = NULL, "banReason" = NULL, "banExpires" = NULL,
        "firstName" = 'Test', "lastName" = 'Staff', organization = 'SkyTruth',
        "organizationType" = '["environmentalOrganization"]'::jsonb, location = 'USA',
        "createdAt" = DEFAULT, "updatedAt" = DEFAULT;

    UPDATE aoi_type SET source_url = NULL WHERE source_url NOT IN (
        'https://www.marineregions.org/eez.php',
        'https://www.marineregions.org/sources.php#iho',
        'https://www.protectedplanet.net/en/thematic-areas/marine-protected-areas'
    );
    UPDATE layer SET notes = NULL, json = NULL,
        source_url = CASE WHEN source_url ~ '^https://storage[.]googleapis[.]com/ceruleanml/aux_datasets/[a-zA-Z0-9_./-]+$'
                          AND source_url !~ '/[.]{1,2}(/|$)' THEN source_url END;
    UPDATE model SET file_path = 'sample-' || id WHERE file_path !~ '^[a-zA-Z0-9_./-]+$'
        OR file_path ~ '(^|/)[.]{1,2}(/|$)';
    UPDATE orchestrator_run SET inference_run_logs = 'redacted' WHERE inference_run_logs IS DISTINCT FROM 'redacted';
    UPDATE sentinel1_grd SET url = tile_prefix || scene_id || tile_suffix
        WHERE url IS DISTINCT FROM tile_prefix || scene_id || tile_suffix;

    IF NOT EXISTS (SELECT FROM pg_trigger WHERE tgrelid = 'public.source_to_tag'::regclass
        AND tgname = 'source_to_tag_sync_exc_state_delete' AND tgenabled = 'O')
       OR EXISTS (SELECT FROM accounts) OR EXISTS (SELECT FROM sessions)
       OR EXISTS (SELECT FROM verifications) OR EXISTS (SELECT FROM subscription)
       OR EXISTS (SELECT FROM filter) OR EXISTS (SELECT FROM historical_run)
       OR EXISTS (SELECT FROM aoi_user) OR EXISTS (SELECT FROM aoi WHERE id = ANY(private_aois))
       OR EXISTS (SELECT FROM tag WHERE public IS NOT TRUE OR owner IS NOT NULL)
       OR EXISTS (SELECT FROM users WHERE id <> ALL(staff_ids)
           OR name IS NOT NULL OR image IS NOT NULL OR "emailConsent" IS NOT NULL
           OR "banReason" IS NOT NULL OR "banExpires" IS NOT NULL
           OR role IS DISTINCT FROM CASE WHEN "emailVerified" AND banned IS NOT TRUE THEN 'admin' ELSE 'user' END)
       OR EXISTS (SELECT FROM hitl_request WHERE escalation IS NOT NULL)
       OR EXISTS (SELECT FROM slick WHERE notes IS NOT NULL)
       OR EXISTS (SELECT FROM slick_to_source WHERE hitl_notes IS NOT NULL OR hitl_user <> ALL(staff_ids))
       OR EXISTS (SELECT FROM orchestrator_run WHERE inference_run_logs IS DISTINCT FROM 'redacted')
       OR EXISTS (SELECT FROM sentinel1_grd WHERE url IS DISTINCT FROM tile_prefix || scene_id || tile_suffix)
    THEN
        RAISE EXCEPTION 'STAGING sanitization failed validation. Rolling back.';
    END IF;
    RAISE NOTICE 'Sanitizer checks passed. Independent validation required.';
END
$sanitize$;
COMMIT;
