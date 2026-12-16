"""Publish sanitized snapshots and deploy the stable TEST database."""

import os
import re
import subprocess
import sys
import tempfile
import time
from getpass import getpass
from pathlib import Path

import psycopg
from psycopg import connect, sql

from stack.branch_database import BACKUP, BRANCH_ROLE, LIVE, NEXT, ROUTE, check_target
from . import cutover, snapshot
from .cutover import mark
from .sample import scene_url_sql

STAGING_LIVE = "cerulean-cloud-staging-database"
TEST_ADMIN = LIVE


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

    if db["user"] != BRANCH_ROLE:
        raise ValueError("Unexpected migration target")
    check_target("test", db["dbname"], db["password"])
    if db["host"] != "127.0.0.1" or snapshot.validate(db) != expected:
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
    endpoint = pulumi("stack", "output", "titiler_sentinel_url")
    with connect(**db) as conn, conn.cursor() as cur:
        if snapshot.revision(cur) != head:
            raise ValueError("Migration did not reach head")
        restore_scene_urls(conn, endpoint)
        for table in snapshot.CORE:
            if not cur.execute(f"SELECT 1 FROM public.{table} LIMIT 1").fetchone():
                raise ValueError(f"Migration emptied {table}")
        cur.execute("SELECT 1 FROM public.slick_plus LIMIT 1")
        cur.execute("SELECT 1 FROM public.source_plus LIMIT 1")
    return head


def isolate(conn, admin, route, password, archive):
    check_target("test", NEXT, password)
    if not ROUTE.fullmatch(route):
        raise ValueError("Invalid TEST deployment ID")
    started = time.monotonic()
    counts = snapshot.download(
        snapshot.bucket(), archive, os.environ["TEST_SNAPSHOT_SHA256"]
    )
    cutover.discard_candidate(conn)
    db_id = sql.Identifier(NEXT)
    conn.execute(
        sql.SQL("CREATE DATABASE {} TEMPLATE template0 ALLOW_CONNECTIONS false").format(
            db_id
        )
    )
    try:
        mark(conn, NEXT, f"{cutover.MARKER}:preparing:{route}:{int(time.time())}")
        conn.execute(
            sql.SQL("""
            REVOKE ALL ON DATABASE {0} FROM PUBLIC;
            GRANT CONNECT, TEMP ON DATABASE {0} TO cerulean_test_branch;
            ALTER DATABASE {0} ALLOW_CONNECTIONS true
        """).format(db_id)
        )
        reader = sql.Identifier(TEST_ADMIN)
        with connect(**dict(admin, dbname=NEXT)) as owner:
            owner.execute(
                sql.SQL("""
                CREATE EXTENSION postgis;
                GRANT CREATE ON SCHEMA public TO cerulean_test_branch;
                GRANT USAGE ON SCHEMA public TO {}
                """).format(reader)
            )
        db = dict(admin, dbname=NEXT, user=BRANCH_ROLE, password=password)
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
        head = upgrade(db, counts, test_admin=conn)
        conn.execute(sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS false").format(db_id))
    except Exception:
        cutover.discard_candidate(conn)
        raise
    mark(conn, NEXT, f"{cutover.MARKER}:ready:{route}:{head}")
    print(f"TEST preparation: {time.monotonic() - started:.1f}s")
    return head


def pulumi(*args):
    return subprocess.check_output(
        ["pulumi", *args, "--stack", "test"], text=True
    ).strip()


def promote(conn, admin, archive):
    from alembic.script import ScriptDirectory

    route = os.environ["TEST_DB_ROUTE"]
    password = os.environ.pop("TEST_BRANCH_PASSWORD")
    rollback = os.environ.get("TEST_ROLLBACK", "")
    if not ROUTE.fullmatch(route):
        raise ValueError("Invalid TEST deployment ID")
    role = conn.execute("""
        SELECT 1 FROM pg_roles r WHERE rolname='cerulean_test_branch' AND rolcanlogin
        AND NOT (rolsuper OR rolcreatedb OR rolcreaterole OR rolreplication OR rolbypassrls)
        AND NOT EXISTS (SELECT FROM pg_auth_members WHERE member=r.oid)
    """)
    if not role.fetchone():
        raise ValueError("Provision a restricted TEST login without role memberships")
    serving = pulumi("stack", "output", "active_database")
    login = dict(admin, user=BRANCH_ROLE, password=password)
    _, state, previous, _, backup = cutover.current(conn, login, serving)
    if (
        state == "live"
        and serving == LIVE
        and pulumi("stack", "output", "test_db_route") != previous
    ):
        raise ValueError("Pulumi disagrees with the live TEST deployment")
    if rollback:
        head = ScriptDirectory("alembic").get_current_head()
        if (
            os.environ["GITHUB_RUN_ATTEMPT"] != "1"
            or not backup
            or backup.deployment("backup")[1:] != (rollback, head)
        ):
            raise ValueError(
                "Dispatch a fresh rollback with the backup ID and matching Alembic head"
            )
        cutover.discard_candidate(conn)
    else:
        head = isolate(conn, admin, route, password, archive)

    # The UI uses the same login as desktop clients. Stop accepting requests
    # until its new revision has the new session and cache namespace.
    with connect(**login, autocommit=True) as branch:
        try:
            cutover.scale_ui("0")
            cutover.switch(conn, branch, login, serving, route, head, rollback)
        except Exception:
            if state == "live" and cutover.current(conn, login, serving)[2] == previous:
                cutover.scale_ui("auto")
            raise
    _, backup_id, revision = cutover.inventory(conn)[BACKUP].deployment("backup")
    message = (
        f"Switched TEST to `{route}`. The offline backup has rollback ID "
        f"`{backup_id}` and Alembic revision `{revision}`. "
        "Use this ID in `rollback_test` on a branch with the matching revision to restore it."
    )
    print(message)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as report:
            print(message, file=report)


def run(action, work):
    env = os.environ
    archive, schema = work / "sample.dump", work / "public.schema"
    if action == "snapshot":
        if env.get("GITHUB_ACTIONS") or not sys.stdin.isatty():
            raise SystemExit("Build snapshots privately from a maintainer terminal")
        approved = env["APPROVED_SCHEMA_SHA256"]
        prod = local(
            5433,
            "cerulean_snapshot_reader",
            getpass("PROD snapshot reader password: "),
            "cerulean-cloud-prod20240903-database",
        )
        with snapshot.scratch_database() as scratch:
            counts = snapshot.build(prod, scratch, schema, approved)
            snapshot.dump(
                scratch, archive, "--exclude-table-data=public.spatial_ref_sys"
            )
        return snapshot.publish(snapshot.bucket(), archive, counts)

    prefix = "cerulean-338116:europe-west1:cerulean-cloud-test-database-instance-"
    if not re.fullmatch(prefix + "[a-z0-9-]+", env["TEST_INSTANCE"]):
        raise ValueError("Unexpected TEST instance")
    admin = local(5433, TEST_ADMIN, pulumi("config", "get", "db:db-password"))
    with connect(**admin, autocommit=True) as conn:
        if not conn.execute(
            "SELECT pg_try_advisory_lock(hashtext('cerulean-test-cutover'))"
        ).fetchone()[0]:
            raise ValueError("Another TEST database operation is running")
        if action == "promote":
            return promote(conn, admin, archive)
        if action == "finish":
            route = env["TEST_DB_ROUTE"]
            if (
                pulumi("stack", "output", "active_database") != LIVE
                or pulumi("stack", "output", "test_db_route") != route
            ):
                raise ValueError("Unexpected TEST routing")
            return cutover.finish(conn, route)
        if action == "expire":
            cutover.discard_candidate(conn, expired_only=True)
            return cutover.cleanup(conn, pulumi("stack", "output", "active_database"))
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
