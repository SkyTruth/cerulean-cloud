"""One protected run waits for one Console restore. No restore permission."""

import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT = "cerulean-338116"
REGION = "europe-west1"
SOURCE = "cerulean-cloud-prod20240903-database"
WINDOW = 2 * 60 * 60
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


def matching_restore(instance, start, backup, principal):
    target = f"projects/{PROJECT}/instances/{instance}"
    since = datetime.fromtimestamp(start, timezone.utc).isoformat()
    entries = gcloud(
        "logging read",
        f'''
        log_id("cloudaudit.googleapis.com/activity")
        resource.type="cloudsql_database"
        resource.labels.database_id="{PROJECT}:{instance}"
        protoPayload.serviceName="cloudsql.googleapis.com"
        protoPayload.methodName="cloudsql.instances.restoreBackup"
        protoPayload.resourceName="{target}"
        timestamp>="{since}"''',
        "--limit=100",
    )
    operation = None
    flags = set()
    for entry in entries:
        op, payload = entry["operation"], entry["protoPayload"]
        operation = operation or op["id"]
        require(
            start <= timestamp(entry["timestamp"]) <= time.time()
            and op["id"] == operation
            and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", operation),
            "Conflicting restore operations",
        )
        require(payload.get("status", {}) in ({}, {"code": 0}), "Restore failed")
        if op.get("first") is True:
            body = payload["request"]["body"]
            require(
                payload["authenticationInfo"]["principalEmail"] == principal
                and body.get("backup") == backup
                and not {"restoreBackupContext", "backupdrBackup"}.intersection(body),
                "Unapproved backup or operator",
            )
            flags.add("first")
        if op.get("last") is True:
            flags.add("last")
    require(len(entries) < 100, "Ambiguous restore history")
    if len(flags) == 2:
        return operation


def verify(instance, start, operation):
    # A second restore invalidates even a genuine, successful audit pair.
    operations = gcloud("sql operations list", "--instance", instance)
    recent = [
        op["name"]
        for op in operations
        if op["operationType"] == "RESTORE_VOLUME"
        and (op["status"] != "DONE" or timestamp(op["endTime"]) >= start)
    ]
    require(recent == [operation], "Missing or competing restore")
    op = gcloud("sql operations describe", operation)
    inserted, ended = timestamp(op["insertTime"]), timestamp(op["endTime"])
    require(
        op["targetProject"] == PROJECT
        and op["targetId"] == instance
        and op["name"] == operation
        and op["operationType"] == "RESTORE_VOLUME"
        and op["status"] == "DONE"
        and not op.get("error")
        and start <= inserted <= ended <= time.time() < start + WINDOW,
        "Restore is stale or unsuccessful",
    )


def sanitize(admin, app, operation, endpoint, key, check):
    import psycopg
    from . import deploy, snapshot

    # The recovery IAM login must be present in the backup. Preserve owner OIDs.
    temporary = dict(app, password=secrets.token_urlsafe(32))
    for attempt in range(30):
        try:
            conn = psycopg.connect(**admin, connect_timeout=10)
            break
        except psycopg.OperationalError:
            if attempt == 29:
                raise
            time.sleep(5)
    owner = deploy.STAGING_LIVE
    with conn:
        databases = conn.execute("""
            SELECT datname FROM pg_database WHERE NOT datistemplate
            AND datname NOT IN ('postgres','cloudsqladmin')
        """).fetchall()
        require(databases == [(SOURCE,)], "Unexpected restored databases")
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
        reader = "cerulean_snapshot_reader"
        roles = {row[0] for row in logins}
        require(roles in ({SOURCE}, {SOURCE, reader}), "Unexpected restored logins")
        check()
        conn.execute(f"""
            ALTER ROLE postgres PASSWORD NULL;
            ALTER ROLE "{SOURCE}" RENAME TO "{owner}";
            ALTER DATABASE "{SOURCE}" RENAME TO "{owner}";
            ALTER DATABASE "{owner}" OWNER TO "{owner}";
            REVOKE CONNECT ON DATABASE "{owner}" FROM PUBLIC
        """)
        if reader in roles:
            conn.execute("ALTER ROLE cerulean_snapshot_reader NOLOGIN PASSWORD NULL")
        conn.pgconn.change_password(owner.encode(), temporary["password"].encode())

    digest = hashlib.sha256(SQL).hexdigest()
    with psycopg.connect(**temporary) as conn:
        check()
        conn.execute(
            "CREATE TEMP TABLE sanitize_request(tile_endpoint text) ON COMMIT DROP"
        )
        conn.execute("INSERT INTO pg_temp.sanitize_request VALUES (%s)", (endpoint,))
        conn.execute(SQL)
        conn.execute("""
            CREATE SCHEMA staging_restore;
            REVOKE ALL ON SCHEMA staging_restore FROM PUBLIC;
            CREATE TABLE staging_restore.receipt(operation text PRIMARY KEY, digest text, db oid, login name);
            REVOKE ALL ON staging_restore.receipt FROM PUBLIC
        """)
        conn.execute(
            """
            INSERT INTO staging_restore.receipt SELECT %s,%s,oid,session_user
            FROM pg_database WHERE datname=current_database()
            """,
            (operation, digest),
        )
        conn.pgconn.change_password(owner.encode(), app["password"].encode())
    with psycopg.connect(**app) as conn:
        receipt = conn.execute("""
            SELECT operation,digest FROM staging_restore.receipt
            WHERE db=(SELECT oid FROM pg_database WHERE datname=current_database()) AND login=session_user
        """).fetchall()
        require(receipt == [(operation, digest)], "Invalid sanitizer receipt")
    snapshot.validate(app, full=True)
    snapshot.check_scene_urls(app, endpoint)
    deploy.check_staging_tile(app, endpoint, key)
    check()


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

    require(not locked(), "STAGING is isolated. Investigate the previous run.")
    if action == "guard":
        return
    from . import deploy

    backup, principal = env["BACKUP"], env["RESTORE_PRINCIPAL"]
    account = env["RESTORE_ACCOUNT"]
    require(
        action == "refresh"
        and env["GITHUB_RUN_ATTEMPT"] == "1"
        and env["GITHUB_REF"] == "refs/heads/main"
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

    ready(require_lock=False)
    binding("create")
    require(locked(), "Missing STAGING isolation tag")
    print(
        "STAGING locked. Waiting for cached connector certificates to expire. Do not restore yet.",
        flush=True,
    )
    time.sleep(65 * 60)
    ready()
    start = time.time()
    print(
        f"Armed for the approved Console restore to {instance} for two hours.",
        flush=True,
    )
    while time.time() < start + WINDOW:
        operation = matching_restore(instance, start, backup, principal)
        if operation:
            break
        time.sleep(20)
    else:
        raise Blocked("No matching restore within two hours")

    def check():
        ready()
        verify(instance, start, operation)

    check()
    print(f"Verified {operation}. Sanitizing STAGING.", flush=True)
    admin = deploy.local(5435, account.removesuffix(".gserviceaccount.com"), "")
    app = deploy.local(
        5434, deploy.STAGING_LIVE, env["STAGING_REFRESH_PASSWORD"], deploy.STAGING_LIVE
    )
    sanitize(admin, app, operation, endpoint, env["STAGING_REFRESH_TITILER_KEY"], check)
    binding("delete")
    print(
        f"Validated {operation} in {time.time() - start:.0f}s. Removed STAGING isolation tag."
    )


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
