"""One protected run waits for one Console restore. No restore permission."""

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


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def approved_restore(instance, backup, principal, start, resume):
    restores = gcloud(
        "sql operations list",
        "--instance",
        instance,
        "--filter=operationType=RESTORE_VOLUME",
    )
    newest = max(restores, key=lambda op: timestamp(op["insertTime"]), default=None)
    if not resume:
        recent = [op for op in restores if timestamp(op["insertTime"]) >= start]
        require(len(recent) <= 1, "Competing restores")
        if not recent or newest["status"] != "DONE":
            return None
    require(
        newest
        and (not resume or newest["name"] == resume)
        and newest["operationType"] == "RESTORE_VOLUME"
        and newest["targetProject"] == PROJECT
        and newest["targetId"] == instance
        and all(op["status"] == "DONE" for op in restores)
        and not newest.get("error"),
        "Missing, competing or failed restore",
    )
    operation = newest["name"]
    entries = gcloud(
        "logging read",
        f'''log_id("cloudaudit.googleapis.com/activity")
        protoPayload.serviceName="cloudsql.googleapis.com"
        protoPayload.methodName="cloudsql.instances.restoreBackup"
        protoPayload.resourceName="projects/{PROJECT}/instances/{instance}"
        operation.id="{operation}"''',
        "--freshness=7d",
    )
    started = finished = False
    for entry in entries:
        op, payload = entry["operation"], entry["protoPayload"]
        require(
            op["id"] == operation and not payload.get("status", {}).get("code"),
            "Conflicting or failed restore",
        )
        if op.get("first"):
            body = payload["request"]["body"]
            require(
                payload["authenticationInfo"]["principalEmail"] == principal
                and body.get("backup") == backup
                and not {"restoreBackupContext", "backupdrBackup"}.intersection(body),
                "Unapproved backup or operator",
            )
            started = True
        finished |= op.get("last", False)
    if started and finished:
        return operation


def sanitize(account, operation, endpoint, check):
    import psycopg
    from . import deploy, snapshot

    live = deploy.STAGING_LIVE
    resuming = os.environ.get("RESUME_OPERATION") == operation
    admin = deploy.local(5435, account.removesuffix(".gserviceaccount.com"), "")
    db = deploy.local(5434, live, secrets.token_urlsafe(32), SOURCE)
    published = deploy.local(5434, live, os.environ["STAGING_REFRESH_PASSWORD"], live)
    digest = hashlib.sha256(SQL).hexdigest()

    def verify_receipt(db):
        with psycopg.connect(**db) as conn:
            receipt = conn.execute("""
                SELECT operation,digest FROM staging_restore.receipt
                WHERE db=(SELECT oid FROM pg_database WHERE datname=current_database()) AND login=session_user
            """).fetchall()
            require(receipt == [(operation, digest)], "Invalid sanitizer receipt")

    def validate(db):
        verify_receipt(db)
        snapshot.validate(db, full=True)
        snapshot.check_scene_urls(db, endpoint)
        deploy.check_staging_tile(
            db, endpoint, os.environ["STAGING_REFRESH_TITILER_KEY"]
        )

    with psycopg.connect(**admin, connect_timeout=30) as conn:
        databases = conn.execute("""
            SELECT datname FROM pg_database WHERE NOT datistemplate
            AND datname NOT IN ('postgres','cloudsqladmin')
        """).fetchall()
        if databases == [(live,)] and resuming:
            # A previous run may have committed the rename before it lost the runner.
            return validate(published)
        require(databases == [(SOURCE,)], "STAGING holds no pending PROD copy")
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
        expected = live if resuming and SOURCE not in roles else SOURCE
        require(roles - {READER} == {expected}, "Unexpected restored logins")
        check()
        if SOURCE in roles:
            conn.execute(f"""
                ALTER ROLE "{SOURCE}" RENAME TO "{live}";
                ALTER ROLE postgres PASSWORD NULL;
                ALTER DATABASE "{SOURCE}" OWNER TO "{live}";
                REVOKE CONNECT ON DATABASE "{SOURCE}" FROM PUBLIC
            """)
        if READER in roles:
            conn.execute(f"ALTER ROLE {READER} NOLOGIN PASSWORD NULL")
        conn.pgconn.change_password(live.encode(), db["password"].encode())

    # Reuse the reviewed public DDL digest, including functions and triggers.
    with tempfile.TemporaryDirectory() as directory:
        schema = Path(directory) / "public.dump"
        snapshot.dump(db, schema, "--schema-only")
        require(
            snapshot.ddl_digest(schema) == os.environ["APPROVED_SCHEMA_SHA256"],
            "Unexpected public schema",
        )
    with psycopg.connect(**db) as conn:
        check()
        receipt = conn.execute(
            "SELECT to_regclass('staging_restore.receipt')"
        ).fetchone()[0]
        if not resuming or not receipt:
            conn.execute("SET LOCAL sanitize.apply = 'on'")
            conn.execute(SQL)
            finish = psycopg.sql.SQL("""
                UPDATE public.sentinel1_grd SET url = {0} WHERE url IS DISTINCT FROM {0};
                CREATE SCHEMA staging_restore;
                REVOKE ALL ON SCHEMA staging_restore FROM PUBLIC;
                CREATE TABLE staging_restore.receipt(operation text PRIMARY KEY, digest text, db oid, login name)
            """)
            conn.execute(finish.format(deploy.scene_url_sql(endpoint)))
            conn.execute(
                """INSERT INTO staging_restore.receipt SELECT %s,%s,oid,session_user
                   FROM pg_database WHERE datname=current_database()""",
                (operation, digest),
            )
    validate(db)
    check()
    # Only now publish the STAGING database and its permanent password, atomically.
    with psycopg.connect(**admin) as conn:
        conn.execute(f'ALTER DATABASE "{SOURCE}" RENAME TO "{live}"')
        conn.pgconn.change_password(live.encode(), published["password"].encode())
    verify_receipt(published)


def check_policy(account, tag):
    # The same tag blocks deployments and activates the project's IAM deny rule.
    policy = gcloud(
        "iam policies get",
        "staging-restore",
        "--kind=denypolicies",
        "--attachment-point=cloudresourcemanager.googleapis.com/projects/734798842681",
    )
    (entry,) = policy["rules"]
    rule = entry["denyRule"]
    tag_key = gcloud("resource-manager tags values describe", tag)["parent"]
    require(
        rule["deniedPrincipals"] == ["principalSet://goog/public:all"]
        and rule["exceptionPrincipals"]
        == [f"principal://iam.googleapis.com/projects/-/serviceAccounts/{account}"]
        and not rule.get("exceptionPermissions")
        and rule["denialCondition"]["expression"]
        == f"resource.matchTagId('{tag_key}', '{tag}')"
        and all(
            f"cloudsql.googleapis.com/instances.{p}" in rule["deniedPermissions"]
            for p in ("connect", "executeSql", "executeSqlReadOnly", "export", "clone")
        ),
        "Missing STAGING access barrier",
    )


def main(action):
    env = os.environ
    connection = env["STAGING_REFRESH_INSTANCE"]
    project, region, instance = connection.split(":")
    tag = env["STAGING_RESTORE_TAG"]
    require(
        (project, region) == (PROJECT, REGION)
        and re.fullmatch(
            "cerulean-cloud-staging-database-instance-[a-z0-9-]+", instance
        )
        and re.fullmatch("tagValues/[0-9]+", tag),
        "Invalid STAGING configuration",
    )
    parent = f"//sqladmin.googleapis.com/projects/{project}/instances/{instance}"
    target = ["--parent", parent, "--location", region]

    def binding(command):
        args = [] if command == "list" else ["--tag-value", tag]
        return gcloud("resource-manager tags bindings", command, *target, *args)

    def locked():
        return any(b["tagValue"] == tag for b in binding("list"))

    if action == "guard":
        require(not locked(), "STAGING is isolated")
        return
    from . import deploy

    backup, principal = env["BACKUP"], env["RESTORE_PRINCIPAL"]
    account = env["RESTORE_ACCOUNT"]
    resume = env.get("RESUME_OPERATION")
    require(
        action == "refresh"
        and re.fullmatch("[0-9a-f]{64}", env["APPROVED_SCHEMA_SHA256"])
        and bool(resume) == locked()
        and re.fullmatch(f"projects/{PROJECT}/backups/[a-zA-Z0-9_-]+", backup)
        and re.fullmatch(r"[\w.+-]+@[\w.-]+", principal)
        and env["RECOVERY_CONFIRMED"] == "true"
        and env["STAGING_REFRESH_PASSWORD"]
        and env["STAGING_REFRESH_TITILER_KEY"],
        "Missing reviewed refresh inputs",
    )
    endpoint = env["STAGING_REFRESH_TITILER_URL"].rstrip("/")
    deploy.scene_url_sql(endpoint)

    def ready(*, require_lock=True):
        if require_lock:
            require(locked(), "Missing STAGING isolation tag")
        check_policy(account, tag)
        info = gcloud("sql instances describe", instance)
        settings = info["settings"]
        tier = re.fullmatch(r"db-custom-(\d+)-(\d+)", settings["tier"])
        flags = {f["name"]: f.get("value") for f in settings["databaseFlags"]}
        require(
            tier
            and int(tier[1]) >= 32
            and int(tier[2]) >= 49152
            and info["databaseVersion"] == "POSTGRES_18"
            and info["connectionName"] == connection
            and info["state"] == "RUNNABLE"
            and settings["connectorEnforcement"] == "REQUIRED"
            and flags.get("cloudsql.iam_authentication") == "on",
            "STAGING isolation or readiness check failed",
        )

    if not resume:
        ready(require_lock=False)
        binding("create")
        require(locked(), "Missing STAGING isolation tag")
        print(
            "STAGING locked. Waiting 65 minutes for cached certificates. Do not restore yet.",
            flush=True,
        )
        time.sleep(65 * 60)
    ready()
    start = time.time()
    if not resume:
        print(f"Armed. Restore {backup} to {instance} in Cloud Console.", flush=True)

    def approved():
        return approved_restore(instance, backup, principal, start, resume)

    while time.time() < start + 7200:
        if operation := approved():
            break
        time.sleep(30)
    else:
        raise Blocked("No approved restore in two hours")

    def check():
        ready()
        require(approved() == operation, "Restore changed during cleanup")

    print(f"Verified restore {operation}. Sanitizing STAGING.", flush=True)
    sanitize(account, operation, endpoint, check)
    check()
    binding("delete")
    print(f"STAGING serves the sanitized copy from {operation}.")


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except Blocked as exc:
        sys.exit(str(exc))
    except Exception as exc:
        # DB errors can contain raw rows. Never release on failure or cancellation.
        sys.exit(
            f"STAGING check failed ({type(exc).__name__}). Check isolation before recovery."
        )
