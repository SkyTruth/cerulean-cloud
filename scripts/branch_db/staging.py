"""Protected STAGING refresh. Never archive full history or replace a live DB in place."""

import argparse
import json
import os
import re
import subprocess
import tempfile
from contextlib import closing
from pathlib import Path

import psycopg2
from psycopg2 import sql

from . import deploy, snapshot

LIVE = "cerulean-cloud-staging-database"
CANDIDATE = "ceru_staging_candidate"
RETIRED = "ceru_staging_retired"
READY = "cerulean-staging-v1:ready:"
OFFLINE = "cerulean-staging-v1:offline"


def destination():
    if not re.fullmatch(
        r"cerulean-338116:europe-west1:cerulean-cloud-staging-database-instance-[a-z0-9-]+",
        os.environ["STAGING_REFRESH_INSTANCE"],
    ):
        raise ValueError("Unexpected STAGING Cloud SQL instance")
    return dict(
        host="127.0.0.1",
        port=5434,
        user=LIVE,
        dbname="postgres",
        password=os.environ.pop("STAGING_REFRESH_PASSWORD"),
    )


def inspect_database(cur, name):
    cur.execute(
        """SELECT pg_has_role(datdba,'USAGE'), datallowconn,
                  shobj_description(oid,'pg_database')
           FROM pg_database WHERE datname=%s AND NOT datistemplate""",
        (name,),
    )
    return cur.fetchone()


def check_live(cur):
    live = inspect_database(cur, LIVE)
    if not live or live[:2] != (True, True):
        raise ValueError("Require ownership of the existing STAGING database")
    if inspect_database(cur, RETIRED):
        raise ValueError("Review the offline STAGING database before another refresh")


def mark_ready(cur, counts):
    cur.execute(
        sql.SQL("COMMENT ON DATABASE {} IS %s").format(sql.Identifier(CANDIDATE)),
        (READY + json.dumps(counts),),
    )


def prepare(admin, prod, approved):
    candidate = dict(admin, dbname=CANDIDATE)
    with closing(psycopg2.connect(**admin)) as conn, conn.cursor() as cur:
        conn.autocommit = True
        check_live(cur)
        # A single slot limits disk use. Never replace an existing candidate.
        cur.execute("CREATE DATABASE ceru_staging_candidate TEMPLATE template0")
        try:
            cur.execute("REVOKE ALL ON DATABASE ceru_staging_candidate FROM PUBLIC")
            with closing(psycopg2.connect(**candidate)) as db, db, db.cursor() as setup:
                setup.execute("CREATE EXTENSION postgis")
            with tempfile.TemporaryDirectory() as directory:
                counts = snapshot.load_baseline(
                    prod,
                    candidate,
                    Path(directory) / "staging.schema",
                    approved,
                    full_history=True,
                )
            print(
                f"Validated STAGING candidate: {snapshot.database_size(candidate)} bytes, {counts}"
            )
            mark_ready(cur, counts)
        except Exception:
            # Only the newly created, never-served candidate. No FORCE.
            cur.execute("DROP DATABASE ceru_staging_candidate")
            raise


def promote(admin):
    from alembic.script import ScriptDirectory

    candidate = dict(admin, dbname=CANDIDATE)
    with closing(psycopg2.connect(**admin)) as conn, conn.cursor() as cur:
        check_live(cur)
        row = inspect_database(cur, CANDIDATE)
        if not row or row[:2] != (True, True) or not (row[2] or "").startswith(READY):
            raise ValueError("No validated STAGING candidate")
        counts = json.loads(row[2][len(READY) :])
        head = ScriptDirectory("alembic").get_current_head()
        with (
            closing(psycopg2.connect(**dict(admin, dbname=LIVE))) as live,
            live.cursor() as current,
        ):
            if snapshot.revision(current) != head:
                raise ValueError("Deploy main to STAGING before promotion")
        conn.commit()
        if snapshot.validate(candidate) != counts:
            raise ValueError("STAGING candidate changed since validation")
        deploy.upgrade(candidate, counts["revision"])
        # Recheck sanitization after main's migrations. Record the new revision
        # separately so a busy database can be retried without another copy.
        updated = snapshot.validate(candidate)
        if updated["revision"] != head:
            raise ValueError("Unexpected STAGING head")
        with conn:
            mark_ready(cur, updated)
        with conn:
            cur.execute("SET LOCAL lock_timeout='5s'")
            check_live(cur)
            cur.execute(
                "SELECT 1 FROM pg_stat_activity WHERE datname IN (%s,%s) LIMIT 1",
                (LIVE, CANDIDATE),
            )
            if cur.fetchone():
                raise ValueError("Drain STAGING connections and retry promotion")
            # Both renames commit together. PostgreSQL also rejects a connection
            # racing the check. Keep the old copy offline for explicit disposal.
            cur.execute(
                sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS false").format(
                    sql.Identifier(LIVE)
                )
            )
            cur.execute(
                sql.SQL("ALTER DATABASE {} RENAME TO ceru_staging_retired").format(
                    sql.Identifier(LIVE)
                )
            )
            cur.execute("COMMENT ON DATABASE ceru_staging_retired IS %s", (OFFLINE,))
            cur.execute(
                sql.SQL("ALTER DATABASE ceru_staging_candidate RENAME TO {}").format(
                    sql.Identifier(LIVE)
                )
            )
            cur.execute(
                sql.SQL("COMMENT ON DATABASE {} IS NULL").format(sql.Identifier(LIVE))
            )
        print(f"Promoted sanitized STAGING at {head}. Previous database is offline.")


def remove_retired(admin):
    with closing(psycopg2.connect(**admin)) as conn, conn.cursor() as cur:
        conn.autocommit = True
        live = inspect_database(cur, LIVE)
        if (
            not live
            or live[:2] != (True, True)
            or inspect_database(cur, RETIRED) != (True, False, OFFLINE)
        ):
            raise ValueError("Expected live STAGING and its marked offline predecessor")
        cur.execute("DROP DATABASE ceru_staging_retired")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "promote", "remove-retired"))
    action = parser.parse_args().action
    admin = destination()
    if action == "prepare":
        prepare(admin, snapshot.reader(), os.environ["APPROVED_SCHEMA_SHA256"])
    elif action == "promote":
        promote(admin)
    else:
        remove_retired(admin)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"{exc.cmd[0]} failed (exit {exc.returncode})") from None
    except psycopg2.Error as exc:
        raise SystemExit(
            f"STAGING refresh failed ({exc.pgcode}, {exc.diag.table_name})"
        ) from None
