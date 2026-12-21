-- Imported as postgres on the isolated destination. Only a SCRAM verifier
-- leaves the runner. No restored password or pre-existing IAM login is needed.
DO $repair$
DECLARE
    restored name := CASE WHEN {resume} THEN {live} ELSE {source} END;
    reader name;
    had_membership boolean;
BEGIN
    PERFORM set_config('search_path', 'pg_catalog, pg_temp', true);
    IF current_database() <> 'postgres' OR current_user <> 'postgres'
       OR NOT EXISTS (SELECT FROM pg_database WHERE datname = {source})
       OR EXISTS (SELECT FROM pg_database WHERE datname = {live}) THEN
        RAISE EXCEPTION 'No unambiguous pending PROD copy';
    END IF;
    IF {resume} AND (SELECT shobj_description(oid, 'pg_database')
                     FROM pg_database WHERE datname = {source}) IS DISTINCT FROM {marker} THEN
        RAISE EXCEPTION 'Restore does not match the original refresh';
    END IF;
    IF EXISTS (SELECT FROM pg_stat_activity WHERE backend_type = 'client backend'
               AND pid <> pg_backend_pid() AND usename NOT LIKE 'cloudsql%') THEN
        RAISE EXCEPTION 'Drain database clients';
    END IF;
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = restored AND rolcanlogin AND rolcreatedb)
       OR EXISTS (SELECT FROM pg_roles WHERE rolcanlogin AND rolname NOT IN
            (restored, {readers}, 'postgres', 'cloudsqladmin', 'cloudsqlagent',
             'cloudsqlconnpooladmin', 'cloudsqlimportexport', 'cloudsqllogical',
             'cloudsqlobservability', 'cloudsqlreplica', 'cloudsqlsuperuser')) THEN
        RAISE EXCEPTION 'Unexpected restored logins or missing CREATEDB';
    END IF;

    IF NOT {resume} THEN
        had_membership := pg_has_role(current_user, restored, 'MEMBER');
        IF NOT had_membership THEN
            GRANT {source_id} TO postgres;
        END IF;
        ALTER ROLE {source_id} RENAME TO {live_id};
        ALTER ROLE postgres PASSWORD NULL;
        ALTER DATABASE {source_id} OWNER TO {live_id};
        REVOKE CONNECT ON DATABASE {source_id} FROM PUBLIC;
        COMMENT ON DATABASE {source_id} IS {marker};
        IF NOT had_membership THEN
            REVOKE {live_id} FROM postgres;
        END IF;
    END IF;
    FOR reader IN SELECT rolname FROM pg_roles WHERE rolname IN ({readers}) LOOP
        EXECUTE format('ALTER ROLE %I NOLOGIN PASSWORD NULL', reader);
    END LOOP;
    ALTER ROLE {live_id} PASSWORD {verifier};
END
$repair$;
