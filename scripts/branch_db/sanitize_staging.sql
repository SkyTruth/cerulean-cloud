-- PostgreSQL 18. In a fresh STAGING session this only previews aggregate counts.
-- For manual review wrap this file in BEGIN READ ONLY and ROLLBACK. The disposable
-- worker supplies a transaction-local typed request, never edits this source.
-- Trigger logs remain staff-only. This does not isolate clients or repair roles.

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
    changed bigint;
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
        WHERE nspname NOT IN ('pg_catalog','pg_toast','information_schema','public','staging_restore')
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
    END IF;

    IF apply_changes THEN
        -- Block concurrent writes while deriving the keep lists and sanitizing.
        LOCK TABLE trigger, users, accounts, sessions, verifications, subscription, filter,
            historical_run, hitl_request, hitl_slick, slick, slick_to_source,
            aoi, aoi_type, aoi_user, aoi_chunks, aoi_eez, aoi_mpa, aoi_iho, slick_to_aoi,
            tag, source_to_tag, layer, model, orchestrator_run, sentinel1_grd,
            aoi_i18n, aoi_type_i18n, cls_i18n, frequency_i18n, layer_i18n,
            permission_i18n, source_type_i18n, tag_i18n
            IN SHARE ROW EXCLUSIVE MODE;
    END IF;

    -- Reviewed public tables at 9c73b5c1d2e4. A revision alone cannot detect
    -- out-of-band PII columns. Never silently skip a new table or column.
    IF EXISTS (
        WITH reviewed(tbl, cols) AS (
            VALUES
                ('accounts', 'accessToken accessTokenExpiresAt accountId createdAt id idToken password providerId refreshToken refreshTokenExpiresAt scope updatedAt userId'),
                ('alembic_version', 'version_num'),
                ('aoi', 'geometry id name type'),
                ('aoi_chunks', 'geometry id'),
                ('aoi_eez', 'aoi_id mrgid sovereigns'),
                ('aoi_i18n', 'aoi_id created_at locale name quality source_checksum status updated_at updated_by'),
                ('aoi_iho', 'aoi_id mrgid'),
                ('aoi_mpa', 'aoi_id desig desig_type mang_auth parent_iso status_yr wdpaid'),
                ('aoi_type', 'citation id long_name short_name source_url table_name update_time'),
                ('aoi_type_i18n', 'aoi_type_id citation created_at locale long_name quality source_checksum status updated_at updated_by'),
                ('aoi_user', 'aoi_id create_time user'),
                ('asa_backfill_receipt_20261120_pre2023', 'id'),
                ('cls', 'description id long_name short_name supercls'),
                ('cls_i18n', 'cls_id created_at description locale long_name quality source_checksum status updated_at updated_by'),
                ('filter', 'create_time id name update_time url'),
                ('frequency', 'id long_name short_name'),
                ('frequency_i18n', 'created_at frequency_id locale long_name quality source_checksum status updated_at updated_by'),
                ('historical_run', 'cli_command date_end date_start dry_run eodag_count geometry git_hash git_tag id queued_task_count submission_end_time submission_error submission_start_time submission_success trigger'),
                ('hitl_request', 'date_notified date_requested escalation id slick user'),
                ('hitl_slick', 'cls confidence id is_duplicate slick update_time user'),
                ('layer', 'citation end_time id json long_name notes short_name source_url start_time update_time'),
                ('layer_i18n', 'citation created_at layer_id locale long_name notes quality source_checksum status updated_at updated_by'),
                ('model', 'backbone_size cls_map epochs file_path id instance_f1 layers name pixel_f1 scale thresholds tile_width_m tile_width_px type update_time zoom_level'),
                ('orchestrator_run', 'asa_batch_queued_at asa_dark_time asa_infra_time asa_natural_time asa_vessel_time base_tiles geometry git_hash git_tag id inference_end_time inference_run_logs inference_start_time model offset_tiles scale sea_ice_date sentinel1_grd success trigger zoom'),
                ('permission', 'id long_name short_name'),
                ('permission_i18n', 'created_at locale long_name permission_id quality source_checksum status updated_at updated_by'),
                ('sentinel1_grd', 'absolute_orbit_number end_time geometry id mode polarization scene_id scihub_ingestion_time start_time url'),
                ('sessions', 'createdAt expiresAt id impersonatedBy ipAddress token updatedAt userAgent userId'),
                ('slick', 'active area aspect_ratio_factor centerlines centroid centroid_3857 cls create_time fill_factor geom_3857 geom_3857_simplified geometric_slick_potential geometry geometry_count hitl_cls id inference_idx largest_area length machine_confidence median_area notes orchestrator_run perimeter polsby_popper precursor_slicks slick_timestamp'),
                ('slick_to_aoi', 'aoi slick'),
                ('slick_to_source', 'active coincidence_score collated_score create_time geojson_fc geometry git_hash git_tag hitl_confidence hitl_notes hitl_time hitl_user hitl_verification id rank slick source'),
                ('source', 'ext_id id type'),
                ('source_dark', 'detection_probability geometry length_m scene_id source_id'),
                ('source_infra', 'ext_name first_detection geometry last_detection last_known_status mmsi operator orig_yr source_id sovereign'),
                ('source_natural', 'geometry source_id'),
                ('source_to_tag', 'create_time source_ext_id source_type tag'),
                ('source_type', 'citation ext_id_name id long_name short_name table_name'),
                ('source_type_i18n', 'citation created_at locale long_name quality source_checksum source_type_id status updated_at updated_by'),
                ('source_vessel', 'ext_name ext_shiptype flag source_id'),
                ('spatial_ref_sys', 'auth_name auth_srid proj4text srid srtext'),
                ('subscription', 'active create_time filter frequency id update_time user'),
                ('supported_locale', 'code english_name fallback_code is_active is_default native_name notes sort_order text_direction'),
                ('tag', 'citation description id long_name owner public read_perm short_name source_profile write_perm'),
                ('tag_i18n', 'citation created_at description locale long_name quality source_checksum status tag_id updated_at updated_by'),
                ('trigger', 'filtered_scene_count id scene_count trigger_logs trigger_time trigger_type'),
                ('users', 'banExpires banReason banned createdAt email emailConsent emailVerified firstName id image lastName location name organization organizationType role updatedAt'),
                ('verifications', 'createdAt expiresAt id identifier updatedAt value')
        ), actual AS (
            SELECT c.relname::text AS tbl,
                   array_agg(a.attname::text ORDER BY a.attname COLLATE "C") AS cols
            FROM pg_class c JOIN pg_attribute a ON c.oid = a.attrelid
            WHERE c.relnamespace = 'public'::regnamespace AND c.relkind IN ('r','p','m','f')
              AND a.attnum > 0 AND NOT a.attisdropped
            GROUP BY c.relname
        )
        SELECT FROM actual FULL JOIN reviewed USING (tbl)
        WHERE actual.cols IS DISTINCT FROM string_to_array(reviewed.cols, ' ') AND NOT
          (actual.tbl IS NULL AND reviewed.tbl IN ('source_natural','asa_backfill_receipt_20261120_pre2023'))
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

    RAISE NOTICE 'Keep % staff, including % verified unbanned admins. Remove % other users.',
        cardinality(staff_ids),
        (SELECT count(*) FROM users WHERE id = ANY(staff_ids) AND "emailVerified" AND banned IS NOT TRUE),
        (SELECT count(*) FROM users WHERE id <> ALL(staff_ids));
    RAISE NOTICE 'Clear % accounts, % sessions, % verification records, % subscriptions, % filters and % historical job records.',
        (SELECT count(*) FROM accounts), (SELECT count(*) FROM sessions),
        (SELECT count(*) FROM verifications), (SELECT count(*) FROM subscription),
        (SELECT count(*) FROM filter), (SELECT count(*) FROM historical_run);
    RAISE NOTICE 'Remove % private or non-reference AOIs, % private tags, % nonstaff reviews and % nonstaff requests.',
        cardinality(private_aois), cardinality(private_tags),
        (SELECT count(*) FROM hitl_slick WHERE "user" <> ALL(staff_ids)),
        (SELECT count(*) FROM hitl_request WHERE "user" <> ALL(staff_ids));
    IF EXISTS (SELECT FROM sentinel1_grd WHERE scene_id IS NULL OR scene_id !~ '^[A-Za-z0-9_]+$') THEN
        RAISE EXCEPTION 'Unexpected scene IDs. Review before rebuilding imagery URLs.';
    END IF;
    RAISE NOTICE 'Rewrite % scene URLs and redact % inference logs. Trigger rows stay unchanged.',
        (SELECT count(*) FROM sentinel1_grd),
        (SELECT count(*) FROM orchestrator_run WHERE inference_run_logs IS DISTINCT FROM 'redacted');
    IF NOT apply_changes THEN
        RAISE NOTICE 'PREVIEW ONLY. No rows changed.';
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
    GET DIAGNOSTICS changed = ROW_COUNT;
    RAISE NOTICE 'Removed notes from % slicks.', changed;
    UPDATE slick_to_source
       SET hitl_notes = NULL,
           hitl_user = CASE WHEN hitl_user = ANY(staff_ids) THEN hitl_user END
     WHERE hitl_notes IS NOT NULL OR hitl_user <> ALL(staff_ids);
    GET DIAGNOSTICS changed = ROW_COUNT;
    RAISE NOTICE 'Scrubbed % source reviews. Verification outcomes retained.', changed;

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
