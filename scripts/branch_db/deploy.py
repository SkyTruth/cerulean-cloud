"""Prepare isolated databases, upgrade before cutover, and retire only known copies."""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from getpass import getpass
from io import BytesIO
from pathlib import Path

import psycopg
from psycopg import connect, sql

from stack.branch_database import BRANCH_NAME, BRANCH_ROLE, check_target
from . import snapshot
from .sample import scene_url_sql

STAGING_LIVE = "cerulean-cloud-staging-database"
STAGING_CANDIDATE = "ceru_staging_candidate"
STAGING_RETIRED = "ceru_staging_retired"
STAGING_READY = "cerulean-staging-v1:ready:"
STAGING_OFFLINE = "cerulean-staging-v1:offline"
STAGING_BUILDING = "cerulean-staging-v1:building"
MARKER = "cerulean-branch-v1"
TEST_ADMIN = "cerulean-cloud-test-database"


def local(port, user, password, dbname="postgres"):
    return dict(
        host="127.0.0.1", port=port, user=user, password=password, dbname=dbname
    )


def restore_scene_urls(conn, endpoint):
    """Rebuild the sanitized TEST archive's placeholder URLs at restore time."""
    return conn.execute(
        sql.SQL("""
        UPDATE public.sentinel1_grd SET url = {}
        WHERE url = 'https://example.invalid/scene/' || id
          AND scene_id ~ '^[A-Za-z0-9_]+$'
        """).format(scene_url_sql(endpoint))
    ).rowcount


def upgrade(db, expected, *, test_admin=None):
    from alembic.script import ScriptDirectory

    if db["user"] == BRANCH_ROLE:
        check_target("test", db["dbname"], db["password"])
    elif test_admin is not None or (db["user"], db["dbname"]) != (
        STAGING_LIVE,
        STAGING_CANDIDATE,
    ):
        raise ValueError("Unexpected migration target")
    staging_candidate = db["dbname"] == STAGING_CANDIDATE
    if (
        db["host"] != "127.0.0.1"
        or snapshot.validate(db, full=staging_candidate) != expected
    ):
        raise ValueError("Unexpected destination or snapshot manifest")
    scripts = ScriptDirectory("alembic")
    head = scripts.get_current_head()
    revisions = {r.revision for r in scripts.walk_revisions()}
    if not head or expected["revision"] not in revisions:
        raise ValueError("Unknown snapshot revision or ambiguous Alembic head")
    url = "postgresql://{user}@{host}:{port}/{dbname}".format(**db)
    # Creating a schema needs CREATE on the database. The shared runtime login
    # only needs that privilege on this new TEST database while Alembic runs.
    if test_admin is not None:
        target = sql.Identifier(db["dbname"])
        test_admin.execute(
            sql.SQL("GRANT CREATE ON DATABASE {} TO cerulean_test_branch").format(
                target
            )
        )
    try:
        subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            check=True,
            env=dict(os.environ, DB_URL=url, PGPASSWORD=db["password"]),
        )
    finally:
        if test_admin is not None:
            test_admin.execute(
                sql.SQL(
                    "REVOKE CREATE ON DATABASE {} FROM cerulean_test_branch"
                ).format(target)
            )
    endpoint = (
        None if staging_candidate else pulumi("stack", "output", "titiler_sentinel_url")
    )
    with connect(**db) as conn, conn.cursor() as cur:
        if snapshot.revision(cur) != head:
            raise ValueError("Migration did not reach head")
        if endpoint is not None:
            restore_scene_urls(conn, endpoint)
        for table in snapshot.CORE:
            if not cur.execute(f"SELECT 1 FROM public.{table} LIMIT 1").fetchone():
                raise ValueError(f"Migration emptied {table}")
        cur.execute("SELECT 1 FROM public.slick_plus LIMIT 1")
        cur.execute("SELECT 1 FROM public.source_plus LIMIT 1")


def mark(conn, name, label):
    if name == TEST_ADMIN or BRANCH_NAME.fullmatch(name):
        label = f"{MARKER}:{label}:{int(time.time())}"
    conn.execute(
        sql.SQL("COMMENT ON DATABASE {} IS {}").format(sql.Identifier(name), label)
    )


def drop_idle(conn, name):
    if name != TEST_ADMIN and not BRANCH_NAME.fullmatch(name):
        raise ValueError("Invalid TEST database")
    target = sql.Identifier(name)
    try:
        conn.execute(sql.SQL("DROP DATABASE {}").format(target))
    except psycopg.errors.ObjectInUse:
        conn.execute(
            sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS false").format(target)
        )
        print(f"Waiting for connections to drain from {name}")


def maintain(conn, serving, retire=False):
    if not retire and serving == "shared":  # Before the first disposable rollout.
        return
    if not BRANCH_NAME.fullmatch(serving):
        raise ValueError("Unknown TEST routing")
    rows = conn.execute("""
        SELECT datname, shobj_description(oid,'pg_database') FROM pg_database
        WHERE NOT datistemplate AND (datdba=current_user::regrole
            OR (datname=current_user AND pg_has_role(datdba,'USAGE')))
    """)
    databases = dict(rows)
    if retire and not (databases.get(serving) or "").startswith(f"{MARKER}:protected:"):
        raise ValueError("Expected a protected TEST database")
    for name, comment in databases.items():
        if name == serving or (name != TEST_ADMIN and not BRANCH_NAME.fullmatch(name)):
            continue
        match = re.fullmatch(
            rf"{MARKER}:(preparing|protected|retired):(\d+)", comment or ""
        )
        if not match:
            continue
        state, timestamp = match.groups()
        if state == "protected":
            if not retire:
                continue
            mark(conn, name, "retired")
        if state == "preparing" and int(timestamp) >= time.time() - 6 * 3600:
            continue
        drop_idle(conn, name)


def isolate(conn, admin, name, password, archive):
    check_target("test", name, password)
    role = conn.execute("""
        SELECT 1 FROM pg_roles r WHERE rolname='cerulean_test_branch' AND rolcanlogin
        AND NOT (rolsuper OR rolcreatedb OR rolcreaterole OR rolreplication OR rolbypassrls)
        AND NOT EXISTS (SELECT FROM pg_auth_members WHERE member=r.oid)
    """)
    if not role.fetchone():
        raise ValueError("Provision a restricted TEST login without role memberships")
    started = time.monotonic()
    counts = snapshot.download(
        snapshot.bucket(), archive, os.environ["TEST_SNAPSHOT_SHA256"]
    )
    db_id = sql.Identifier(name)
    conn.execute(sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(db_id))
    try:
        mark(conn, name, "preparing")
        conn.execute(
            sql.SQL("""
            REVOKE ALL ON DATABASE {0} FROM PUBLIC;
            GRANT CONNECT, TEMP ON DATABASE {0} TO cerulean_test_branch
        """).format(db_id)
        )
        reader = sql.Identifier(TEST_ADMIN)
        with connect(**dict(admin, dbname=name)) as owner:
            owner.execute(
                sql.SQL("""
                CREATE EXTENSION postgis;
                GRANT CREATE ON SCHEMA public TO cerulean_test_branch;
                GRANT USAGE ON SCHEMA public TO {}
                """).format(reader)
            )
        db = dict(admin, dbname=name, user=BRANCH_ROLE, password=password)
        # Both pg_restore and Alembic create objects as the branch login. Set its
        # defaults in this database first so new application schemas are covered too.
        with connect(**db) as branch:
            branch.execute(
                sql.SQL("""
                ALTER DEFAULT PRIVILEGES GRANT USAGE ON SCHEMAS TO {0};
                ALTER DEFAULT PRIVILEGES GRANT SELECT ON TABLES TO {0};
                ALTER DEFAULT PRIVILEGES GRANT SELECT ON SEQUENCES TO {0}
                """).format(reader)
            )
        restoring = time.monotonic()
        snapshot.restore(db, archive)
        elapsed = time.monotonic() - restoring
        print(f"Restored {archive.stat().st_size} bytes in {elapsed:.2f}s", counts)
        snapshot.measure(db)
        upgrade(db, counts, test_admin=conn)
    except Exception:
        mark(conn, name, "retired")
        drop_idle(conn, name)
        raise
    # A partial Pulumi rollout can have clients using both databases.
    mark(conn, name, "protected")
    print(f"TEST preparation: {time.monotonic() - started:.1f}s")


def check_staging_tile(db, endpoint, key):
    """Fetch a tile through the approved endpoint using a point inside a real slick."""
    import httpx
    import mercantile
    from PIL import Image

    with connect(**db) as conn:
        scene = conn.execute(
            sql.SQL("""
            SELECT g.url, {}, ST_X(p), ST_Y(p)
            FROM public.slick s
            JOIN public.orchestrator_run r ON r.id=s.orchestrator_run
            JOIN public.sentinel1_grd g ON g.id=r.sentinel1_grd
            CROSS JOIN LATERAL ST_PointOnSurface(s.geometry::geometry) AS point(p)
            WHERE s.active AND abs(ST_Y(p)) < 85 AND g.scene_id ~ '^[A-Za-z0-9_]+$'
            ORDER BY s.id DESC LIMIT 1
            """).format(scene_url_sql(endpoint))
        ).fetchone()
    if not scene or scene[0] != scene[1]:
        raise ValueError("No usable STAGING slick tile")
    tile = mercantile.tile(scene[2], scene[3], 11)
    url = scene[1].format(z=tile.z, x=tile.x, y=tile.y)
    response = httpx.get(
        url,
        headers={"Authorization": f"Bearer {key}"},
        timeout=45,
        follow_redirects=False,
    )
    response.raise_for_status()
    with Image.open(BytesIO(response.content), formats=["PNG", "JPEG"]) as image:
        if image.size != (256, 256):
            raise ValueError("Unexpected STAGING tile dimensions")
        low, high = image.convert("L").getextrema()
        if low == high:
            raise ValueError("Blank STAGING imagery tile")


def staging(
    conn, admin, action, schema=None, prod=None, approved=None, *, tiler_key=None
):
    # Preparation can run alongside normal deploys but never another refresh.
    if admin["user"] != STAGING_LIVE or admin["dbname"] != "postgres":
        raise ValueError("Expected STAGING maintenance login")
    lock = "SELECT pg_try_advisory_lock(hashtext('staging-refresh'))"
    if not conn.execute(lock).fetchone()[0]:
        raise ValueError("STAGING refresh already running")
    rows = conn.execute("""
        SELECT datname, pg_has_role(datdba,'USAGE'), datallowconn, shobj_description(oid,'pg_database')
        FROM pg_database WHERE NOT datistemplate
    """)
    state = {row[0]: row[1:] for row in rows}
    if state.get(STAGING_LIVE, ())[:2] != (True, True):
        raise ValueError("Expected live STAGING owned by this login")
    if action == "remove-retired":
        if state.get(STAGING_RETIRED) != (True, False, STAGING_OFFLINE):
            raise ValueError("Missing marked offline predecessor")
        return conn.execute("DROP DATABASE ceru_staging_retired")
    if STAGING_RETIRED in state:
        raise ValueError("Review offline STAGING before another refresh")
    db = dict(admin, dbname=STAGING_CANDIDATE)
    if action == "prepare":
        # Creation fails if the slot is occupied. Only drop a copy we just created.
        conn.execute(
            "CREATE DATABASE ceru_staging_candidate TEMPLATE template0 ALLOW_CONNECTIONS false"
        )
        try:
            mark(conn, STAGING_CANDIDATE, STAGING_BUILDING)
            conn.execute("""
                REVOKE ALL ON DATABASE ceru_staging_candidate FROM PUBLIC;
                ALTER DATABASE ceru_staging_candidate ALLOW_CONNECTIONS true
            """)
            with connect(**db) as owner:
                owner.execute("CREATE EXTENSION postgis")
                owner.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
            counts = snapshot.build(
                prod,
                db,
                schema,
                approved,
                staging_endpoint=os.environ["STAGING_REFRESH_TITILER_URL"],
            )
            mark(conn, STAGING_CANDIDATE, STAGING_READY + json.dumps(counts))
        except Exception:
            conn.execute("DROP DATABASE ceru_staging_candidate")
            raise
        return
    owner, enabled, marker = state.get(STAGING_CANDIDATE, (False, False, None))
    ready = owner and enabled and (marker or "").startswith(STAGING_READY)
    if action == "discard" and (ready or (owner and marker == STAGING_BUILDING)):
        return conn.execute("DROP DATABASE ceru_staging_candidate")
    if action != "promote" or not ready:
        raise ValueError("Expected a validated STAGING candidate")
    from alembic.script import ScriptDirectory

    if not tiler_key:
        raise ValueError("STAGING promotion needs a TiTiler key")
    endpoint = os.environ["STAGING_REFRESH_TITILER_URL"]
    live = dict(admin, dbname=STAGING_LIVE)
    with connect(**live) as current, current.cursor() as cur:
        if snapshot.revision(cur) != ScriptDirectory("alembic").get_current_head():
            raise ValueError("Deploy main to STAGING first")
    snapshot.check_scene_urls(db, endpoint)
    upgrade(db, json.loads(marker[len(STAGING_READY) :]))
    # Keep the migrated candidate retryable if clients have not drained.
    counts = snapshot.validate(db, full=True)
    mark(conn, STAGING_CANDIDATE, STAGING_READY + json.dumps(counts))
    snapshot.check_scene_urls(db, endpoint)
    check_staging_tile(db, endpoint, tiler_key)
    with conn.transaction():
        sessions = """
            SELECT 1 FROM pg_stat_activity
            WHERE datname IN (%s,%s) AND backend_type IS DISTINCT FROM 'autovacuum worker'
            LIMIT 1
        """
        if conn.execute(sessions, (STAGING_LIVE, STAGING_CANDIDATE)).fetchone():
            raise ValueError("Drain STAGING connections and retry")
        conn.execute("""
            SET LOCAL lock_timeout='5s';
            ALTER DATABASE "cerulean-cloud-staging-database" ALLOW_CONNECTIONS false;
            ALTER DATABASE "cerulean-cloud-staging-database" RENAME TO ceru_staging_retired;
            ALTER DATABASE ceru_staging_candidate RENAME TO "cerulean-cloud-staging-database";
        """)
        mark(conn, STAGING_RETIRED, STAGING_OFFLINE)
        mark(conn, STAGING_LIVE, None)
    try:
        check_staging_tile(live, endpoint, tiler_key)
    except Exception as exc:
        raise RuntimeError(
            "STAGING swap committed but imagery check failed. Keep traffic paused "
            "and retain the offline predecessor."
        ) from exc


def pulumi(*args):
    return subprocess.check_output(
        ["pulumi", *args, "--stack", "test"], text=True
    ).strip()


def detach_legacy_database(conn):
    # Otherwise the first Pulumi update would drop the live DB before UI health.
    resources = json.loads(pulumi("stack", "export"))["deployment"]["resources"]
    for resource in resources:
        if (
            resource["type"] == "gcp:sql/database:Database"
            and resource["outputs"]["name"] == TEST_ADMIN
        ):
            mark(conn, TEST_ADMIN, "protected")
            pulumi("state", "delete", resource["urn"], "--yes")


def run(action, work):
    env = os.environ
    archive, schema = work / "sample.dump", work / "public.schema"
    prod = approved = None
    if action in ("snapshot", "prepare"):
        if env.get("GITHUB_ACTIONS") or not sys.stdin.isatty():
            raise SystemExit("Build snapshots privately from a maintainer terminal")
        approved = env["APPROVED_SCHEMA_SHA256"]
        prod = local(
            5433,
            "cerulean_snapshot_reader",
            getpass("PROD snapshot reader password: "),
            "cerulean-cloud-prod20240903-database",
        )
    if action == "snapshot":
        with snapshot.scratch_database() as scratch:
            counts = snapshot.build(prod, scratch, schema, approved)
            snapshot.dump(
                scratch, archive, "--exclude-table-data=public.spatial_ref_sys"
            )
        return snapshot.publish(snapshot.bucket(), archive, counts)

    if action in ("promote", "discard", "remove-retired") and (
        env.get("GITHUB_REF") != "refs/heads/main"
        or env.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
        or env.get("GITHUB_RUN_ATTEMPT") != "1"
    ):
        raise ValueError("Start a fresh database maintenance workflow on main")

    if action in ("prepare", "promote", "discard", "remove-retired"):
        prefix = (
            "cerulean-338116:europe-west1:cerulean-cloud-staging-database-instance-"
        )
        if not re.fullmatch(prefix + "[a-z0-9-]+", env["STAGING_REFRESH_INSTANCE"]):
            raise ValueError("Unexpected STAGING instance")
        password = (
            getpass("STAGING database owner password: ")
            if action == "prepare"
            else env.pop("STAGING_REFRESH_PASSWORD")
        )
        admin = local(5434, STAGING_LIVE, password)
        with connect(**admin, autocommit=True) as conn:
            return staging(
                conn,
                admin,
                action,
                schema,
                prod,
                approved,
                tiler_key=env.pop("STAGING_REFRESH_TITILER_KEY", None),
            )

    prefix = "cerulean-338116:europe-west1:cerulean-cloud-test-database-instance-"
    if not re.fullmatch(prefix + "[a-z0-9-]+", env["TEST_INSTANCE"]):
        raise ValueError("Unexpected TEST instance")
    admin = local(5433, TEST_ADMIN, pulumi("config", "get", "db:db-password"))
    with connect(**admin, autocommit=True) as conn:
        if action == "isolate":
            password = env.pop("TEST_BRANCH_PASSWORD")
            isolate(conn, admin, env["TEST_BRANCH_DATABASE"], password, archive)
            return detach_legacy_database(conn)
        serving = pulumi("stack", "output", "active_database")
        if action == "retire" and serving != env["TEST_BRANCH_DATABASE"]:
            raise ValueError("Unexpected TEST routing")
        if action in ("retire", "expire"):
            return maintain(conn, serving, retire=action == "retire")
        raise ValueError("Unknown operation")


if __name__ == "__main__":
    try:
        with tempfile.TemporaryDirectory() as directory:
            run(sys.argv[1], Path(directory))
    except psycopg.Error as exc:
        raise SystemExit(
            f"{sys.argv[1]} failed ({type(exc).__name__}, {exc.sqlstate}, {exc.diag.table_name})"
        ) from None
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            f"{sys.argv[1]} failed in {exc.cmd[0]} (exit {exc.returncode})"
        ) from None
