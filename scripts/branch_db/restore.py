"""Wait for an approved Console restore and publish the sanitized copy last."""

import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

PROJECT = "cerulean-338116"
REGION = "europe-west1"
SOURCE = "cerulean-cloud-prod20240903-database"
READER = "cerulean_snapshot_reader"
SQL = Path(__file__).with_name("sanitize_staging.sql").read_bytes()


class Blocked(Exception):
    """Only fixed diagnostic messages may reach the workflow log."""


def require(condition, reason):
    if not condition:
        raise Blocked(reason)


def gcloud(command, *args):
    flags = ["--quiet", "--project", PROJECT, "--format=json"]
    data = subprocess.check_output(
        ["gcloud", *command.split(), *args, *flags], stderr=subprocess.PIPE, timeout=600
    )
    return json.loads(data or "null")


def restores(instance):
    return gcloud(
        "sql operations list",
        "--instance",
        instance,
        "--filter=operationType=RESTORE_VOLUME",
    )


def wait_for_restore(instance, backup):
    start = time.time()
    print(f"Waiting for Console restore of {backup} to {instance}.", flush=True)
    while time.time() < start + 7200:
        recent = [
            op
            for op in restores(instance)
            if datetime.fromisoformat(op["insertTime"]).timestamp() >= start
        ]
        require(len(recent) <= 1, "Competing restores")
        if recent and recent[0]["status"] == "DONE":
            op = recent[0]
            require(not op.get("error"), "Restore failed")
            entries = gcloud(
                "logging read",
                f'''log_id("cloudaudit.googleapis.com/activity")
                protoPayload.serviceName="cloudsql.googleapis.com"
                protoPayload.methodName="cloudsql.instances.restoreBackup"
                protoPayload.resourceName="projects/{PROJECT}/instances/{instance}"
                operation.id="{op["name"]}"''',
            )
            started = finished = False
            for entry in entries:
                event, payload = entry["operation"], entry["protoPayload"]
                require(
                    event["id"] == op["name"]
                    and not payload.get("status", {}).get("code"),
                    "Conflicting or failed restore",
                )
                if event.get("first"):
                    body = payload["request"]["body"]
                    require(
                        body.get("backup") == backup
                        and not {"restoreBackupContext", "backupdrBackup"}.intersection(
                            body
                        ),
                        "Unapproved backup",
                    )
                    started = True
                finished |= event.get("last", False)
            if started and finished:
                return op["name"]
        time.sleep(30)
    raise Blocked("No approved restore in two hours")


def refresh(instance):
    import psycopg
    from . import deploy, snapshot

    env = os.environ
    backup, account = env["BACKUP"], env["RESTORE_ACCOUNT"]
    resume = env.get("RESUME_OPERATION")
    live = deploy.STAGING_LIVE
    endpoint = env["STAGING_REFRESH_TITILER_URL"].rstrip("/")
    scene_url = deploy.scene_url_sql(endpoint)
    require(
        re.fullmatch(f"projects/{PROJECT}/backups/[a-zA-Z0-9_-]+", backup)
        and re.fullmatch("[0-9a-f]{64}", env["APPROVED_SCHEMA_SHA256"])
        and env["RECOVERY_CONFIRMED"] == "true"
        and env["STAGING_REFRESH_PASSWORD"]
        and account,
        "Missing reviewed refresh inputs",
    )
    info = gcloud("sql instances describe", instance)
    require(
        info["connectionName"] == env["STAGING_REFRESH_INSTANCE"]
        and info["state"] == "RUNNABLE"
        and any(
            flag["name"] == "cloudsql.iam_authentication" and flag.get("value") == "on"
            for flag in info["settings"].get("databaseFlags", [])
        ),
        "STAGING or recovery login unavailable",
    )

    operation = resume or wait_for_restore(instance, backup)
    marker = f"cerulean-refresh:{operation}:{backup}"
    admin = deploy.local(5435, account.removesuffix(".gserviceaccount.com"), "")
    db = deploy.local(5434, live, secrets.token_urlsafe(32), SOURCE)
    digest = hashlib.sha256(SQL).hexdigest()

    def check():
        operations = restores(instance)
        op = next((o for o in operations if o["name"] == operation), None)
        require(
            op
            and op["operationType"] == "RESTORE_VOLUME"
            and op["targetId"] == instance
            and op["targetProject"] == PROJECT
            and not op.get("error")
            and all(
                o["status"] == "DONE"
                and (
                    o is op
                    or datetime.fromisoformat(o["insertTime"])
                    < datetime.fromisoformat(op["insertTime"])
                )
                for o in operations
            ),
            "Missing, competing or failed restore",
        )

    check()
    print(f"Verifying STAGING copy for restore {operation}.", flush=True)
    with psycopg.connect(**admin, connect_timeout=30) as conn:
        databases = dict(
            conn.execute(
                """
            SELECT datname, shobj_description(oid,'pg_database') FROM pg_database
            WHERE datname IN (%s, %s)
        """,
                (SOURCE, live),
            ).fetchall()
        )
        require(
            SOURCE in databases and live not in databases,
            "No unambiguous pending PROD copy",
        )
        require(
            not resume or databases[SOURCE] == marker,
            "Restore does not match the original refresh",
        )
        clients = conn.execute("""
            SELECT pid FROM pg_stat_activity WHERE backend_type='client backend'
            AND pid<>pg_backend_pid() AND usename NOT LIKE 'cloudsql%'
        """).fetchall()
        require(not clients, "Drain database clients")
        logins = conn.execute("""
            SELECT rolname FROM pg_roles WHERE rolcanlogin AND rolname NOT IN
            (current_user,'postgres','cloudsqladmin','cloudsqlagent','cloudsqlconnpooladmin',
             'cloudsqlimportexport','cloudsqllogical','cloudsqlobservability','cloudsqlreplica')
        """)
        roles = {r[0] for r in logins}
        require(
            roles - {READER} == {live if resume else SOURCE},
            "Unexpected restored logins",
        )
        if not resume:
            conn.execute(f"""
                ALTER ROLE "{SOURCE}" RENAME TO "{live}";
                ALTER ROLE postgres PASSWORD NULL;
                ALTER DATABASE "{SOURCE}" OWNER TO "{live}";
                REVOKE CONNECT ON DATABASE "{SOURCE}" FROM PUBLIC
            """)
            # A retry must identify this exact copy before changing any credentials.
            conn.execute(
                psycopg.sql.SQL("COMMENT ON DATABASE {} IS {}").format(
                    psycopg.sql.Identifier(SOURCE), marker
                )
            )
        if READER in roles:
            conn.execute(f"ALTER ROLE {READER} NOLOGIN PASSWORD NULL")
        conn.pgconn.change_password(live.encode(), db["password"].encode())

    with tempfile.TemporaryDirectory() as directory:
        schema = Path(directory) / "public.dump"
        snapshot.dump(db, schema, "--schema-only")
        require(
            snapshot.ddl_digest(schema, skip_indexes=True)
            == env["APPROVED_SCHEMA_SHA256"],
            "Unexpected public schema",
        )
    with psycopg.connect(**db) as conn:
        check()
        if (
            not resume
            or not conn.execute(
                "SELECT to_regclass('staging_restore.receipt')"
            ).fetchone()[0]
        ):
            conn.execute("SET LOCAL sanitize.apply = 'on'")
            conn.execute(SQL)
            finish = psycopg.sql.SQL("""
                UPDATE public.sentinel1_grd SET url = {0} WHERE url IS DISTINCT FROM {0};
                CREATE SCHEMA staging_restore;
                REVOKE ALL ON SCHEMA staging_restore FROM PUBLIC;
                CREATE TABLE staging_restore.receipt(operation text PRIMARY KEY, digest text, db oid, login name)
            """)
            conn.execute(finish.format(scene_url))
            conn.execute(
                """INSERT INTO staging_restore.receipt SELECT %s,%s,oid,session_user
                   FROM pg_database WHERE datname=current_database()""",
                (operation, digest),
            )
    with psycopg.connect(**db) as conn:
        receipt = conn.execute("""
            SELECT operation,digest FROM staging_restore.receipt
            WHERE db=(SELECT oid FROM pg_database WHERE datname=current_database()) AND login=session_user
        """).fetchall()
        require(receipt == [(operation, digest)], "Invalid sanitizer receipt")
    snapshot.validate(db, full=True)
    snapshot.check_scene_urls(db, endpoint)
    check()
    # Publish the STAGING database and permanent password together, only after validation.
    with psycopg.connect(**admin) as conn:
        conn.execute(f'COMMENT ON DATABASE "{SOURCE}" IS NULL')
        conn.execute(f'ALTER DATABASE "{SOURCE}" RENAME TO "{live}"')
        conn.pgconn.change_password(
            live.encode(), env["STAGING_REFRESH_PASSWORD"].encode()
        )
    print(f"Published sanitized STAGING database for {operation}.")


def main(action):
    project, region, instance = os.environ["STAGING_REFRESH_INSTANCE"].split(":")
    require(
        (project, region) == (PROJECT, REGION)
        and re.fullmatch(
            "cerulean-cloud-staging-database-instance-[a-z0-9-]+", instance
        ),
        "Invalid STAGING configuration",
    )
    if action == "guard":
        require(
            all(op["status"] == "DONE" for op in restores(instance)),
            "Restore in progress",
        )
        databases = gcloud("sql databases list", "--instance", instance)
        require(
            all(db["name"] != SOURCE for db in databases),
            "STAGING has an unpublished PROD copy",
        )
        return
    require(action == "refresh", "Invalid operation")
    refresh(instance)


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except Blocked as exc:
        sys.exit(str(exc))
    except Exception as exc:
        # Database errors can contain raw rows.
        sys.exit(
            f"STAGING check failed ({type(exc).__name__}). Keep the copy isolated."
        )
