"""Serialized TEST deploy lifecycle. Never downgrade, stamp or reuse a database."""

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

import psycopg2
from psycopg2 import sql

from stack.branch_database import BRANCH_NAME, BRANCH_ROLE, check_target

from . import snapshot

MARKER = "cerulean-branch-v1"
PREPARATION_TIMEOUT = 6 * 3600


def mark(cur, name, state):
    if not BRANCH_NAME.fullmatch(name):
        raise ValueError("Invalid branch database")
    cur.execute(
        sql.SQL("COMMENT ON DATABASE {} IS %s").format(sql.Identifier(name)),
        (f"{MARKER}:{state}:{int(time.time())}",),
    )


def maintain(cur, serving, *, retire=False):
    """Only retire on an explicitly successful rollout. Never force disconnects."""
    if serving != "shared" and not BRANCH_NAME.fullmatch(serving):
        raise ValueError("Invalid serving database")
    cur.execute("""
        SELECT datname, shobj_description(oid,'pg_database')
        FROM pg_database WHERE datdba = current_user::regrole AND NOT datistemplate
    """)
    for name, comment in cur.fetchall():
        if not BRANCH_NAME.fullmatch(name) or name == serving:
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
            mark(cur, name, "retired")
        if state == "preparing" and int(timestamp) >= time.time() - PREPARATION_TIMEOUT:
            continue
        drop_idle(cur, name)


def drop_idle(cur, name):
    if not BRANCH_NAME.fullmatch(name):
        raise ValueError("Invalid branch database")
    try:
        cur.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))
        print(f"Removed {name}")
    except psycopg2.errors.ObjectInUse:
        print(f"Skipping connected database {name}")


def provision(cur, admin, name, password):
    check_target("test", name, password)
    cur.execute(
        """
        SELECT rolcanlogin AND NOT (rolsuper OR rolcreatedb OR rolcreaterole OR rolreplication OR rolbypassrls)
            AND NOT EXISTS (SELECT FROM pg_auth_members WHERE member=r.oid)
        FROM pg_roles r WHERE rolname=%s
    """,
        (BRANCH_ROLE,),
    )
    if cur.fetchone() != (True,):
        raise ValueError(
            "Provision an unprivileged TEST branch login with no role memberships"
        )
    cur.execute(
        sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(sql.Identifier(name))
    )
    mark(cur, name, "preparing")
    with (
        closing(psycopg2.connect(**dict(admin, dbname=name))) as conn,
        conn,
        conn.cursor() as setup,
    ):
        setup.execute("CREATE EXTENSION postgis")
        setup.execute("GRANT CREATE ON SCHEMA public TO cerulean_test_branch")
    return dict(admin, dbname=name, user=BRANCH_ROLE, password=password)


def migrate(db, expected):
    check_target("test", db["dbname"], db["password"])
    if db["user"] != BRANCH_ROLE or db["host"] != "127.0.0.1":
        raise ValueError("Refusing to migrate an unexpected target")
    if snapshot.validate(db) != expected:
        raise ValueError("Restored database does not match the snapshot manifest")
    if expected["orchestrator_run"] > snapshot.RUN_LIMIT:
        raise ValueError("Too many TEST orchestrator runs")
    upgrade(db, expected["revision"])


def upgrade(db, baseline):
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    config = Config("alembic.ini")
    scripts = ScriptDirectory.from_config(config)
    head = scripts.get_current_head()
    if not head or baseline not in {r.revision for r in scripts.walk_revisions()}:
        raise ValueError(
            "Branch must contain the snapshot revision and have a single head"
        )
    # Let libpq supply the password without URL interpolation or logging.
    url = "postgresql://{user}@{host}:{port}/{dbname}".format(**db)
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        check=True,
        env=dict(os.environ, DB_URL=url, PGPASSWORD=db["password"]),
    )
    with closing(psycopg2.connect(**db)) as conn, conn.cursor() as cur:
        if snapshot.revision(cur) != head:
            raise ValueError("Migration did not reach head")
        for table in snapshot.CORE:
            cur.execute(f'SELECT EXISTS (SELECT FROM public."{table}")')
            if not cur.fetchone()[0]:
                raise ValueError(f"Migration emptied {table}")
        cur.execute("SELECT 1 FROM public.slick_plus LIMIT 1")
        cur.execute("SELECT 1 FROM public.source_plus LIMIT 1")
    print(f"Validated {db['dbname']} from {baseline} to {head}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "retire", "expire"))
    args = parser.parse_args()
    instance = os.environ["TEST_INSTANCE"]
    if not re.fullmatch(
        r"cerulean-338116:europe-west1:cerulean-cloud-test-database-instance-[a-z0-9-]+",
        instance,
    ):
        raise ValueError("Unexpected TEST Cloud SQL instance")
    name = os.environ.get("TEST_BRANCH_DATABASE")
    # Shared deployments already started their migration proxy. Reuse it so
    # ordinary branches need neither the snapshot tools nor a second proxy.
    admin = dict(
        host="127.0.0.1",
        port=5432 if args.action == "retire" and not name else 5433,
        user="cerulean-cloud-test-database",
        dbname="postgres",
        password=subprocess.check_output(
            ["pulumi", "config", "get", "db:db-password", "--stack", "test"], text=True
        ).strip(),
    )
    with closing(psycopg2.connect(**admin)) as conn, conn.cursor() as cur:
        conn.autocommit = True
        if args.action in ("expire", "retire"):
            deployed = subprocess.check_output(
                ["pulumi", "stack", "output", "active_database", "--stack", "test"],
                text=True,
            ).strip()
            if args.action == "retire" and deployed != (
                os.environ["TEST_BRANCH_DATABASE"] or "shared"
            ):
                raise ValueError(
                    "Unexpected TEST routing, keeping all databases protected"
                )
            maintain(cur, deployed, retire=args.action == "retire")
        else:
            with tempfile.TemporaryDirectory() as directory:
                archive = Path(directory) / "sample.dump"
                started = time.monotonic()
                counts = snapshot.download(archive)
                db = provision(cur, admin, name, os.environ["TEST_BRANCH_PASSWORD"])
                try:
                    snapshot.restore(db, archive)
                    size = snapshot.database_size(db)
                    print(
                        f"TEST restore: {time.monotonic() - started:.1f}s, "
                        f"{archive.stat().st_size} archive bytes, {size} database bytes, {counts}"
                    )
                    if size > snapshot.MAX_DATABASE_BYTES:
                        raise ValueError("Restored TEST database exceeds size budget")
                    snapshot.analyze(db)
                    migrate(db, counts)
                    print(f"TEST preparation: {time.monotonic() - started:.1f}s")
                except Exception:
                    # This attempt created it and Pulumi has never seen it.
                    mark(cur, name, "retired")
                    drop_idle(cur, name)
                    raise
                # An interrupted Pulumi update can leave a mix of service revisions
                # pointing at both databases. Keep both until a successful rollout.
                mark(cur, name, "protected")


if __name__ == "__main__":
    main()
