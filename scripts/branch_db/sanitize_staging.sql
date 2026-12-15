-- Runs only in the state the restore workflow creates: the STAGING login inside a
-- database still named for PROD. Neither live PROD nor live STAGING has both.
DO $sanitize$
DECLARE
    staff_ids bigint[];
    private_aois bigint[];
    private_tags bigint[];
    translation_table text;
BEGIN
    IF current_database() <> 'cerulean-cloud-prod20240903-database'
       OR current_user <> 'cerulean-cloud-staging-database' OR session_user <> current_user THEN
        RAISE EXCEPTION 'Refusing to run outside a PROD copy quarantined by the STAGING restore workflow';
    END IF;
    PERFORM pg_catalog.set_config('search_path', 'pg_catalog, public, pg_temp', true);
    IF EXISTS (
        SELECT FROM pg_namespace
        WHERE nspname NOT IN ('pg_catalog','pg_toast','information_schema','public')
          AND nspname !~ '^pg_(toast_)?temp_[0-9]+$'
    ) THEN
        RAISE EXCEPTION 'Unexpected database schema';
    END IF;

    IF (SELECT tgenabled FROM pg_trigger WHERE tgrelid = 'public.source_to_tag'::regclass
        AND tgname = 'source_to_tag_sync_exc_state_delete') IS DISTINCT FROM 'O' THEN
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

    IF current_setting('sanitize.apply', true) IS DISTINCT FROM 'on' THEN
        RAISE NOTICE 'Preview only. Keeping % staff. Removing % private areas and % private tags.',
            cardinality(staff_ids), cardinality(private_aois), cardinality(private_tags);
        RETURN;
    END IF;

    TRUNCATE sessions, accounts, verifications, subscription, filter, historical_run;

    DELETE FROM hitl_request WHERE "user" <> ALL(staff_ids);
    DELETE FROM hitl_slick WHERE "user" <> ALL(staff_ids);
    UPDATE hitl_request SET escalation = NULL WHERE escalation IS NOT NULL;
    UPDATE slick SET notes = NULL WHERE notes IS NOT NULL;
    UPDATE slick_to_source
       SET hitl_notes = NULL,
           hitl_user = CASE WHEN hitl_user = ANY(staff_ids) THEN hitl_user END
     WHERE hitl_notes IS NOT NULL OR hitl_user <> ALL(staff_ids);

    DELETE FROM slick_to_aoi WHERE aoi = ANY(private_aois);
    DELETE FROM aoi_chunks WHERE id = ANY(private_aois);
    DELETE FROM aoi_i18n WHERE aoi_id = ANY(private_aois);
    DELETE FROM aoi_eez WHERE aoi_id = ANY(private_aois);
    DELETE FROM aoi_iho WHERE aoi_id = ANY(private_aois);
    DELETE FROM aoi_mpa WHERE aoi_id = ANY(private_aois);
    DELETE FROM aoi_user WHERE aoi_id = ANY(private_aois);
    DELETE FROM aoi WHERE id = ANY(private_aois);

    IF cardinality(private_tags) > 0 THEN
        -- Preserve inactive source matches when removing the private 'exc' tag.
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
END
$sanitize$;
