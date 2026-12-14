"""Disposable PostgreSQL rehearsal only. Deliberately excluded from the observer.

The only supported target is a private socket-only test cluster. No CLI, remote
DSN, live service driver or fallback to application/production credentials.
"""

import hashlib
from pathlib import Path

import psycopg

from scripts.staging_restore.control import OPERATION, fresh

from . import deploy, snapshot
from .sample import STAFF, scene_url_sql
from stack.tipg_staff_access import STAFF_TABLES

SOURCE = "cerulean-cloud-prod20240903-database"
STAGING = deploy.STAGING_LIVE
SQL = Path(__file__).with_name("sanitize_staging.sql").read_bytes()
DIGEST = hashlib.sha256(SQL).hexdigest()


class Disposable:
    def __init__(self, directory, password, endpoint):
        root = Path(directory).resolve()
        if not (root / "pg" / "PG_VERSION").is_file() or not password:
            raise ValueError("Expected a disposable cluster")
        self.admin = dict(
            host=str(root),
            port=5432,
            dbname="postgres",
            user="postgres",
            connect_timeout=5,
            options="-csearch_path=pg_catalog,public,pg_temp -cstatement_timeout=300000",
        )
        self.app = dict(self.admin, dbname=STAGING, user=STAGING, password=password)
        scene_url_sql(endpoint)
        self.endpoint = endpoint.rstrip("/")

    def bootstrap(self):
        with psycopg.connect(**self.admin) as conn:
            if conn.execute("""
                SELECT current_database(),current_user,session_user,current_setting('listen_addresses'),
                    current_setting('data_directory'),inet_server_addr()
            """).fetchone() != (
                "postgres",
                "postgres",
                "postgres",
                "",
                self.admin["host"] + "/pg",
                None,
            ):
                raise ValueError("Wrong rehearsal cluster")
            databases = conn.execute("""
                SELECT datname,pg_get_userbyid(datdba) FROM pg_database
                WHERE datname NOT IN ('template0','template1','postgres')
            """).fetchall()
            if databases not in ([(SOURCE, SOURCE)], [(STAGING, STAGING)]):
                raise ValueError("Ambiguous databases or ownership")
            owner = databases[0][0]
            roles = conn.execute(
                """
                SELECT rolname FROM pg_roles WHERE oid>=16384 AND
                    (rolname NOT IN (%s, 'cerulean_snapshot_reader') OR rolsuper OR
                     rolcreaterole OR rolcreatedb OR rolreplication OR rolbypassrls)
                UNION ALL SELECT 'membership' FROM pg_auth_members WHERE member>=16384 OR roleid>=16384
            """,
                (owner,),
            ).fetchall()
            if (
                roles
                or conn.execute("""
                SELECT 1 FROM pg_stat_activity WHERE backend_type='client backend' AND pid<>pg_backend_pid()
            """).fetchone()
            ):
                raise ValueError("Unexpected roles, grants or sessions")
            # Renaming preserves the owner OID of every restored object.
            if owner == SOURCE:
                conn.execute(
                    'ALTER ROLE "cerulean-cloud-prod20240903-database" RENAME TO "cerulean-cloud-staging-database"'
                )
                conn.execute(
                    'ALTER DATABASE "cerulean-cloud-prod20240903-database" RENAME TO "cerulean-cloud-staging-database"'
                )
            conn.execute(
                'REVOKE ALL ON DATABASE "cerulean-cloud-staging-database" FROM PUBLIC'
            )
            if conn.execute(
                "SELECT 1 FROM pg_roles WHERE rolname='cerulean_snapshot_reader'"
            ).fetchone():
                conn.execute(
                    "ALTER ROLE cerulean_snapshot_reader NOLOGIN PASSWORD NULL"
                )
                conn.execute(
                    'REVOKE ALL ON DATABASE "cerulean-cloud-staging-database" FROM cerulean_snapshot_reader'
                )
            conn.pgconn.change_password(STAGING.encode(), self.app["password"].encode())
        with psycopg.connect(**dict(self.admin, dbname=STAGING)) as conn:
            if conn.execute(
                "SELECT 1 FROM pg_roles WHERE rolname='cerulean_snapshot_reader'"
            ).fetchone():
                conn.execute("""
                    REVOKE ALL ON ALL TABLES IN SCHEMA public FROM cerulean_snapshot_reader;
                    REVOKE ALL ON SCHEMA public FROM cerulean_snapshot_reader
                """)
        with psycopg.connect(**self.app) as conn:
            self.identity(conn)

    @staticmethod
    def identity(conn):
        if conn.execute("""
            SELECT current_database(),session_user,current_user,pg_get_userbyid(datdba),
                   current_setting('listen_addresses'),inet_server_addr()
            FROM pg_database WHERE datname=current_database()
        """).fetchone() != (STAGING, STAGING, STAGING, STAGING, "", None):
            raise ValueError("Wrong STAGING identity")
        if conn.execute("""
            SELECT 1 FROM pg_class c
            WHERE relnamespace='public'::regnamespace AND relkind IN ('r','p','m','f')
              AND relname<>'spatial_ref_sys' AND (pg_get_userbyid(relowner)<>current_user
                OR EXISTS (SELECT 1 FROM aclexplode(relacl) WHERE grantee<>relowner))
            UNION ALL SELECT 1 FROM pg_roles WHERE rolcanlogin AND rolname NOT IN ('postgres',current_user)
        """).fetchone():
            raise ValueError("Unexpected ownership or grant")

    def apply(self, operation):
        if not OPERATION.fullmatch(operation):
            raise ValueError("Invalid operation")
        with psycopg.connect(**self.app) as conn:
            self.identity(conn)
            # CREATE (without IF NOT EXISTS) rejects any existing receipt or
            # conflicting schema, including a retry after an uncertain commit.
            conn.execute("""
                CREATE SCHEMA staging_restore;
                REVOKE ALL ON SCHEMA staging_restore FROM PUBLIC;
                CREATE TABLE staging_restore.receipt (
                    operation text PRIMARY KEY, digest text NOT NULL, db name NOT NULL,
                    login name NOT NULL, db_oid oid NOT NULL
                );
                REVOKE ALL ON staging_restore.receipt FROM PUBLIC;
                CREATE TEMP TABLE sanitize_request(confirmed boolean NOT NULL,
                    tile_endpoint text NOT NULL) ON COMMIT DROP
            """)
            conn.execute(
                "INSERT INTO pg_temp.sanitize_request VALUES (%s,%s)",
                (True, self.endpoint),
            )
            conn.execute(SQL)
            self.check_policy(conn)
            conn.execute(
                """
                INSERT INTO staging_restore.receipt
                SELECT %s,%s,current_database(),session_user,oid FROM pg_database WHERE datname=current_database()
            """,
                (operation, DIGEST),
            )

    @staticmethod
    def check_policy(conn):
        if conn.execute(f"""
                WITH staff AS (SELECT id FROM users WHERE {STAFF})
                SELECT EXISTS (SELECT 1 FROM hitl_slick WHERE "user" NOT IN (SELECT id FROM staff))
                    OR EXISTS (SELECT 1 FROM hitl_request WHERE "user" NOT IN (SELECT id FROM staff))
                    OR EXISTS (SELECT 1 FROM slick_to_source WHERE hitl_user NOT IN (SELECT id FROM staff))
                    OR EXISTS (SELECT 1 FROM layer WHERE notes IS NOT NULL OR json IS NOT NULL OR
                        source_url !~ '^https://storage[.]googleapis[.]com/ceruleanml/aux_datasets/[a-zA-Z0-9_./-]+$'
                        OR source_url ~ '/[.]{{1,2}}(/|$)')
                    OR EXISTS (SELECT 1 FROM model WHERE file_path !~ '^[a-zA-Z0-9_./-]+$'
                        OR file_path ~ '(^|/)[.]{{1,2}}(/|$)')
                    OR EXISTS (SELECT 1 FROM aoi_type WHERE source_url NOT IN (
                        'https://www.marineregions.org/eez.php',
                        'https://www.marineregions.org/sources.php#iho',
                        'https://www.protectedplanet.net/en/thematic-areas/marine-protected-areas'))
            """).fetchone()[0]:
            raise ValueError("Unexpected attribution or resource")
        for table in (
            "aoi",
            "aoi_type",
            "cls",
            "frequency",
            "layer",
            "permission",
            "source_type",
            "tag",
        ):
            if conn.execute(
                f"SELECT 1 FROM {table}_i18n WHERE status IS DISTINCT FROM 'published' OR updated_by IS NOT NULL LIMIT 1"
            ).fetchone():
                raise ValueError("Unexpected translation")

    def validate(self, operation, tile_key):
        # Reconnect even on the uninterrupted path. No receipt means stop.
        with psycopg.connect(**self.app) as conn:
            conn.execute("SET TRANSACTION READ ONLY")
            self.identity(conn)
            if conn.execute("""
                SELECT operation,digest,db,login FROM staging_restore.receipt
                WHERE db_oid=(SELECT oid FROM pg_database WHERE datname=current_database())
            """).fetchall() != [(operation, DIGEST, STAGING, STAGING)]:
                raise ValueError("Invalid receipt")
            conn.execute(SQL)  # preview rechecks columns, revision and the EXC trigger
            self.check_policy(conn)
        counts = snapshot.validate(self.app, full=True)
        snapshot.check_scene_urls(self.app, self.endpoint)
        deploy.check_staging_tile(self.app, self.endpoint, tile_key)
        return counts


def check_access(probes):
    """Validate restricted probe results before restoring any simulated service."""
    if (
        probes["anonymous_staff_status"] not in (401, 403)
        or probes["staff_tables"] != {f"public.{name}" for name in STAFF_TABLES}
        or "public.slick_plus" not in probes["public_tables"]
        or probes["public_tables"]
        & {
            "public.trigger",
            "public.users",
            "public.hitl_slick",
            "staging_restore.receipt",
        }
        or probes["staff_sign_in"] is not True
        or probes["known_review"] is not True
        or any(probes[channel] is not False for channel in ("email", "crm", "alerts"))
    ):
        raise ValueError("Restricted probes failed")


def rehearse(store, target, api, clock, cluster, services, tile_key, *, resume=False):
    """Exercise the proposed release sequence with a disposable cluster and simulated services."""
    active, generation = store.read("active")
    refresh = active["refresh"]
    approval, _ = store.read("approvals/" + refresh)
    observed, version = store.read("progress/" + refresh)
    if (
        not observed
        or observed["phase"] != "OBSERVED"
        or approval["target"] != target.resource
    ):
        raise ValueError("No verified observation")
    operation = observed["operation"]
    key = "rehearsal/" + refresh
    previous, revision = store.read(key)
    if previous and previous["phase"] == "COMPLETE":
        return
    if resume:
        if not previous or previous["phase"] not in ("SANITIZING", "VALIDATING"):
            raise ValueError("No interrupted transaction to validate")
    elif previous:
        raise ValueError("Rehearsal already claimed")

    def check():
        if (
            store.read("active") != (active, generation)
            or store.read("progress/" + refresh) != (observed, version)
            or store.read("claims/" + operation)[0] != active
            or store.read(key)[1] != revision
        ):
            raise ValueError("Stale restore claim")
        fresh(api, target, approval, operation, clock())
        if clock() >= approval["expires"]:
            raise ValueError("Expired observation")

    def advance(phase):
        nonlocal revision
        revision = store.write(key, dict(phase=phase, operation=operation), revision)

    advance("VALIDATING" if resume else "RESTORE_VERIFIED")
    try:
        services.require_isolated()
        if not resume:
            advance("BOOTSTRAPPING")
            check()
            cluster.bootstrap()
            advance("SANITIZING")
            check()
            cluster.apply(operation)
            advance("VALIDATING")
        check()
        counts = cluster.validate(operation, tile_key)
        check_access(services.smoke())
        advance("REOPENING")
        check()
        services.restore(
            {k: v for k, v in approval["enabled"].items() if k != "intake"}
        )
        services.verify()
        check()
        services.intake(approval["enabled"]["intake"])
        advance("COMPLETE")
        return counts
    except Exception:
        services.isolate()
        advance("BLOCKED")
        raise RuntimeError("Rehearsal blocked") from None
