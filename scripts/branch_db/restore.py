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
COPIED_READERS = {"cerulean_snapshot_reader", "cc_ro_ethan", "cc_ro_skytruth"}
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


def tag_args(instance):
    return (
        f"--parent=//sqladmin.googleapis.com/projects/{PROJECT}/instances/{instance}",
        f"--location={REGION}",
    )


def isolated(instance):
    tag = os.environ["STAGING_REFRESH_TAG"]
    bindings = gcloud(
        "resource-manager tags bindings list", *tag_args(instance), "--effective"
    )
    return any(b["tagValue"] == tag and not b.get("inherited") for b in bindings)


def isolation_policy(key, value, account):
    return {
        "deniedPrincipals": ["principalSet://goog/public:all"],
        "exceptionPrincipals": [
            f"principal://iam.googleapis.com/projects/-/serviceAccounts/{account}"
        ],
        "deniedPermissions": [
            f"cloudsql.googleapis.com/instances.{permission}"
            for permission in (
                "connect",
                "executeSql",
                "executeSqlReadOnly",
                "export",
                "clone",
                "import",
            )
        ],
        "denialCondition": {"expression": f"resource.matchTagId('{key}', '{value}')"},
    }


def check_isolation(instance, *, before_lock=False):
    env = os.environ
    info = gcloud("sql instances describe", instance)
    require(
        info["connectionName"] == env["STAGING_REFRESH_INSTANCE"]
        and info["state"] == "RUNNABLE"
        and info["settings"].get("connectorEnforcement") == "REQUIRED",
        "Require the exact running STAGING instance with connector enforcement",
    )
    tag = gcloud("resource-manager tags values describe", env["STAGING_REFRESH_TAG"])
    policy = gcloud(
        "iam policies get",
        "staging-refresh-isolation",
        "--kind=denypolicies",
        "--attachment-point=cloudresourcemanager.googleapis.com/projects/734798842681",
    )
    expected = isolation_policy(tag["parent"], tag["name"], env["RESTORE_ACCOUNT"])
    rules = [item["denyRule"] for item in policy["rules"] if "denyRule" in item]
    require(
        tag["name"] == env["STAGING_REFRESH_TAG"]
        and any(
            rule.get("deniedPrincipals") == expected["deniedPrincipals"]
            and rule.get("exceptionPrincipals") == expected["exceptionPrincipals"]
            and set(rule["deniedPermissions"]) >= set(expected["deniedPermissions"])
            and not rule.get("exceptionPermissions")
            and rule.get("denialCondition", {}).get("expression")
            == expected["denialCondition"]["expression"]
            for rule in rules
        ),
        "Missing STAGING isolation policy",
    )
    if not before_lock:
        require(isolated(instance), "STAGING isolation tag missing")


def set_isolation(instance, lock):
    gcloud(
        "resource-manager tags bindings " + ("create" if lock else "delete"),
        *tag_args(instance),
        "--tag-value=" + os.environ["STAGING_REFRESH_TAG"],
    )
    for _ in range(30):
        if isolated(instance) == lock:
            return
        time.sleep(5)
    raise Blocked("Could not verify STAGING isolation tag change")


def login_sql(db, marker, resume):
    from psycopg import pq, sql

    # libpq needs a connection handle to generate SCRAM verifiers. With the
    # algorithm specified it needs no authenticated connection or server query.
    handle = pq.PGconn.connect_start(b"host=127.0.0.1 port=5434 dbname=postgres")
    try:
        verifier = handle.encrypt_password(
            db["password"].encode(), db["user"].encode(), b"scram-sha-256"
        ).decode("ascii")
    finally:
        handle.finish()
    return (
        sql.SQL(Path(__file__).with_name("restore_logins.sql").read_text())
        .format(
            source=sql.Literal(SOURCE),
            source_id=sql.Identifier(SOURCE),
            live=sql.Literal(db["user"]),
            live_id=sql.Identifier(db["user"]),
            readers=sql.SQL(", ").join(map(sql.Literal, sorted(COPIED_READERS))),
            resume=sql.Literal(bool(resume)),
            marker=sql.Literal(marker),
            verifier=sql.Literal(verifier),
        )
        .as_string()
    )


def recovery_bucket():
    from google.cloud import storage

    bucket = storage.Client().get_bucket(os.environ["STAGING_RECOVERY_BUCKET"])
    iam = bucket.iam_configuration
    require(
        iam.public_access_prevention == "enforced"
        and iam.uniform_bucket_level_access_enabled,
        "Require a private recovery bucket with uniform access",
    )
    return bucket


def repair_logins(instance, statement):
    bucket = recovery_bucket()
    blob = bucket.blob(f"recovery-{secrets.token_hex(16)}.sql")
    blob.upload_from_string(statement, if_generation_match=0)
    try:
        gcloud(
            "sql import sql",
            instance,
            f"gs://{bucket.name}/{blob.name}",
            "--database=postgres",
            "--user=postgres",
        )
    finally:
        blob.delete(if_generation_match=blob.generation)


def restores(instance):
    return gcloud(
        "sql operations list",
        "--instance",
        instance,
        "--filter=operationType=RESTORE_VOLUME",
    )


def inserted(op):
    return datetime.fromisoformat(op["insertTime"]).timestamp()


def wait_for_restore(instance, backup):
    start = time.time()
    print(f"Waiting for Console restore of {backup} to {instance}.", flush=True)
    while time.time() < start + 7200:
        require(isolated(instance), "STAGING isolation tag missing")
        recent = [op for op in restores(instance) if inserted(op) >= start]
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
                    other = {"restoreBackupContext", "backupdrBackup"} & body.keys()
                    require(
                        body.get("backup") == backup and not other, "Unapproved backup"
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
        and re.fullmatch(
            r"[a-z][a-z0-9-]+@cerulean-338116\.iam\.gserviceaccount\.com", account
        )
        and re.fullmatch(r"tagValues/[0-9]+", env["STAGING_REFRESH_TAG"])
        and re.fullmatch(
            r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", env["STAGING_RECOVERY_BUCKET"]
        ),
        "Missing reviewed refresh inputs",
    )
    if not resume:
        check_isolation(instance, before_lock=True)
        recovery_bucket()
        previous = restores(instance)
        require(all(op["status"] == "DONE" for op in previous), "Restore in progress")
        if not isolated(instance):
            set_isolation(instance, True)
        # Existing connectors can still hold a one-hour client certificate.
        print(
            "STAGING isolated. Waiting 65 minutes for connector certificates to expire.",
            flush=True,
        )
        time.sleep(65 * 60)
        require(
            {op["name"] for op in restores(instance)}
            == {op["name"] for op in previous},
            "Unexpected restore during isolation. Keep the copy isolated.",
        )
    check_isolation(instance)
    operation = resume or wait_for_restore(instance, backup)
    require(re.fullmatch("[a-zA-Z0-9_-]+", operation), "Invalid restore ID")
    marker = f"cerulean-refresh:{operation}:{backup}"
    db = deploy.local(5434, live, secrets.token_urlsafe(32), SOURCE)
    digest = hashlib.sha256(SQL).hexdigest()

    def check():
        check_isolation(instance)
        operations = restores(instance)
        require(
            operations and all(o["status"] == "DONE" for o in operations),
            "Missing or active restore",
        )
        op = max(operations, key=inserted)
        require(
            op["name"] == operation
            and op["operationType"] == "RESTORE_VOLUME"
            and op["targetId"] == instance
            and op["targetProject"] == PROJECT
            and not op.get("error")
            and all(o is op or inserted(o) < inserted(op) for o in operations),
            "Missing, competing or failed restore",
        )

    check()
    print(f"Verifying STAGING copy for restore {operation}.", flush=True)
    repair_logins(instance, login_sql(db, marker, resume))

    with tempfile.TemporaryDirectory() as directory:
        schema = Path(directory) / "public.dump"
        snapshot.dump(db, schema, "--schema-only")
        require(
            snapshot.ddl_digest(schema, skip_indexes=True)
            == env["APPROVED_SCHEMA_SHA256"],
            "Unexpected public schema",
        )

    def verify_receipt(connection):
        receipt = connection.execute("""
            SELECT operation,digest FROM staging_restore.receipt
            WHERE db=(SELECT oid FROM pg_database WHERE datname=current_database()) AND login=session_user
        """).fetchall()
        require(receipt == [(operation, digest)], "Invalid sanitizer receipt")

    with psycopg.connect(**db) as conn:
        check()
        receipt = conn.execute(
            "SELECT to_regclass('staging_restore.receipt')"
        ).fetchone()[0]
        if not resume or not receipt:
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
        verify_receipt(conn)
    snapshot.validate(db, full=True)
    snapshot.check_scene_urls(db, endpoint)
    check()
    # Publish the STAGING database and permanent password together, only after validation.
    with psycopg.connect(**dict(db, dbname="postgres")) as conn:
        deploy.mark(conn, SOURCE, None)
        conn.execute(f'ALTER DATABASE "{SOURCE}" RENAME TO "{live}"')
        conn.pgconn.change_password(
            live.encode(), env["STAGING_REFRESH_PASSWORD"].encode()
        )
    published = dict(db, dbname=live, password=env["STAGING_REFRESH_PASSWORD"])
    with psycopg.connect(**published, connect_timeout=30) as conn:
        verify_receipt(conn)
    check()
    set_isolation(instance, False)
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
        if os.environ.get("STAGING_REFRESH_TAG"):
            require(not isolated(instance), "STAGING is isolated for maintenance")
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
