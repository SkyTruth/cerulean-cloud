"""Prepare isolated databases, upgrade before cutover, and retire only known copies."""

import json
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

from stack.branch_database import BRANCH_NAME, BRANCH_ROLE, check_target
from . import snapshot

LIVE = "cerulean-cloud-staging-database"
CANDIDATE = "ceru_staging_candidate"
RETIRED = "ceru_staging_retired"
READY = "cerulean-staging-v1:ready:"
OFFLINE = "cerulean-staging-v1:offline"
BUILDING = "cerulean-staging-v1:building"
MARKER = "cerulean-branch-v1"


def local(port, user, password, dbname="postgres"):
    return dict(
        host="127.0.0.1", port=port, user=user, password=password, dbname=dbname
    )


def upgrade(db, expected):
    from alembic.script import ScriptDirectory

    if db["dbname"] != CANDIDATE:
        check_target("test", db["dbname"], db["password"])
        if db["user"] != BRANCH_ROLE:
            raise ValueError("Expected restricted TEST login")
    if db["host"] != "127.0.0.1" or snapshot.validate(db) != expected:
        raise ValueError("Unexpected destination or snapshot manifest")
    scripts = ScriptDirectory("alembic")
    head = scripts.get_current_head()
    revisions = {r.revision for r in scripts.walk_revisions()}
    if not head or expected["revision"] not in revisions:
        raise ValueError("Unknown snapshot revision or ambiguous Alembic head")
    url = "postgresql://{user}@{host}:{port}/{dbname}".format(**db)
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        check=True,
        env=dict(os.environ, DB_URL=url, PGPASSWORD=db["password"]),
    )
    with connect(**db) as conn, conn.cursor() as cur:
        if snapshot.revision(cur) != head:
            raise ValueError("Migration did not reach head")
        for table in snapshot.CORE:
            if not cur.execute(f"SELECT 1 FROM public.{table} LIMIT 1").fetchone():
                raise ValueError(f"Migration emptied {table}")
        cur.execute("SELECT 1 FROM public.slick_plus LIMIT 1")
        cur.execute("SELECT 1 FROM public.source_plus LIMIT 1")


def mark(conn, name, label):
    if BRANCH_NAME.fullmatch(name):
        label = f"{MARKER}:{label}:{int(time.time())}"
    conn.execute(
        sql.SQL("COMMENT ON DATABASE {} IS {}").format(sql.Identifier(name), label)
    )


def drop_idle(conn, name):
    if not BRANCH_NAME.fullmatch(name):
        raise ValueError("Invalid TEST database")
    try:
        conn.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))
    except psycopg.errors.ObjectInUse:
        print(f"Skipping connected database {name}")


def maintain(conn, serving, retire=False):
    if serving != "shared" and not BRANCH_NAME.fullmatch(serving):
        raise ValueError("Unknown TEST routing")
    for name, comment in conn.execute("""
        SELECT datname, shobj_description(oid,'pg_database') FROM pg_database
        WHERE datdba=current_user::regrole AND NOT datistemplate
    """):
        if name == serving or not BRANCH_NAME.fullmatch(name):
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
        with connect(**dict(admin, dbname=name)) as owner:
            owner.execute(
                "CREATE EXTENSION postgis; GRANT CREATE ON SCHEMA public TO cerulean_test_branch"
            )
        db = dict(admin, dbname=name, user=BRANCH_ROLE, password=password)
        restoring = time.monotonic()
        snapshot.restore(db, archive)
        elapsed = time.monotonic() - restoring
        print(f"Restored {archive.stat().st_size} bytes in {elapsed:.2f}s", counts)
        snapshot.measure(db)
        upgrade(db, counts)
    except Exception:
        mark(conn, name, "retired")
        drop_idle(conn, name)
        raise
    # A partial Pulumi rollout can have clients using both databases.
    mark(conn, name, "protected")
    print(f"TEST preparation: {time.monotonic() - started:.1f}s")


def staging(conn, admin, action, schema=None, prod=None, approved=None):
    # Preparation can run alongside normal deploys but never another refresh.
    lock = "SELECT pg_try_advisory_lock(hashtext('staging-refresh'))"
    if not conn.execute(lock).fetchone()[0]:
        raise ValueError("STAGING refresh already running")
    rows = conn.execute("""
        SELECT datname, pg_has_role(datdba,'USAGE'), datallowconn, shobj_description(oid,'pg_database')
        FROM pg_database WHERE NOT datistemplate
    """)
    state = {row[0]: row[1:] for row in rows}
    if state.get(LIVE, ())[:2] != (True, True):
        raise ValueError("Expected live STAGING owned by this login")
    if action == "remove-retired":
        if state.get(RETIRED) != (True, False, OFFLINE):
            raise ValueError("Missing marked offline predecessor")
        return conn.execute("DROP DATABASE ceru_staging_retired")
    if RETIRED in state:
        raise ValueError("Review offline STAGING before another refresh")
    db = dict(admin, dbname=CANDIDATE)
    if action == "prepare":
        # Creation fails if the slot is occupied. Only drop a copy we just created.
        conn.execute("CREATE DATABASE ceru_staging_candidate TEMPLATE template0")
        try:
            mark(conn, CANDIDATE, BUILDING)
            conn.execute("REVOKE ALL ON DATABASE ceru_staging_candidate FROM PUBLIC")
            with connect(**db) as owner:
                owner.execute("CREATE EXTENSION postgis")
            counts = snapshot.build(prod, db, schema, approved, full=True)
            mark(conn, CANDIDATE, READY + json.dumps(counts))
        except Exception:
            conn.execute("DROP DATABASE ceru_staging_candidate")
            raise
        return
    owner, enabled, marker = state.get(CANDIDATE, (False, False, None))
    ready = owner and enabled and (marker or "").startswith(READY)
    if action == "discard" and (ready or (owner and marker == BUILDING)):
        return conn.execute("DROP DATABASE ceru_staging_candidate")
    if action != "promote" or not ready:
        raise ValueError("Expected a validated STAGING candidate")
    from alembic.script import ScriptDirectory

    with connect(**dict(admin, dbname=LIVE)) as current, current.cursor() as cur:
        if snapshot.revision(cur) != ScriptDirectory("alembic").get_current_head():
            raise ValueError("Deploy main to STAGING first")
    upgrade(db, json.loads(marker[len(READY) :]))
    # Keep the migrated candidate retryable if clients have not drained.
    mark(conn, CANDIDATE, READY + json.dumps(snapshot.validate(db)))
    with conn.transaction():
        sessions = "SELECT 1 FROM pg_stat_activity WHERE datname IN (%s,%s) LIMIT 1"
        if conn.execute(sessions, (LIVE, CANDIDATE)).fetchone():
            raise ValueError("Drain STAGING connections and retry")
        conn.execute("""
            SET LOCAL lock_timeout='5s';
            ALTER DATABASE "cerulean-cloud-staging-database" ALLOW_CONNECTIONS false;
            ALTER DATABASE "cerulean-cloud-staging-database" RENAME TO ceru_staging_retired;
            ALTER DATABASE ceru_staging_candidate RENAME TO "cerulean-cloud-staging-database";
        """)
        mark(conn, RETIRED, OFFLINE)
        mark(conn, LIVE, None)


def pulumi(*args):
    return subprocess.check_output(
        ["pulumi", *args, "--stack", "test"], text=True
    ).strip()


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
        admin = local(5434, LIVE, password)
        with connect(**admin, autocommit=True) as conn:
            return staging(conn, admin, action, schema, prod, approved)

    prefix = "cerulean-338116:europe-west1:cerulean-cloud-test-database-instance-"
    if not re.fullmatch(prefix + "[a-z0-9-]+", env["TEST_INSTANCE"]):
        raise ValueError("Unexpected TEST instance")
    name = env.get("TEST_BRANCH_DATABASE")
    port = 5432 if action == "retire" and not name else 5433
    admin = local(
        port, "cerulean-cloud-test-database", pulumi("config", "get", "db:db-password")
    )
    with connect(**admin, autocommit=True) as conn:
        if action == "isolate":
            password = env.pop("TEST_BRANCH_PASSWORD")
            return isolate(conn, admin, name, password, archive)
        serving = pulumi("stack", "output", "active_database")
        if action == "retire" and serving != (env["TEST_BRANCH_DATABASE"] or "shared"):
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
