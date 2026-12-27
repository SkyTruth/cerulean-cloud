"""Build a sanitized sample from one approved, read-only PostgreSQL snapshot."""

import hashlib
import json
import os
import re
import shlex
import subprocess
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone

from google.cloud import storage
from psycopg import connect, sql

from .sample import PUBLIC_AOI_TYPES, ROLE, RUN_LIMIT, STAFF, projections, scene_url_sql

CORE = ("orchestrator_run", "sentinel1_grd", "slick", "slick_to_source", "source")
EMPTY = "sessions accounts verifications aoi_user filter subscription".split()
MAX_ARCHIVE_BYTES, MAX_DATABASE_BYTES = 1024**3, 4 * 1024**3
PREFIX = "cerulean/v4"
KEY = re.compile(rf"{PREFIX}/\d{{8}}T\d{{6}}Z-\w+\.dump")
SCHEMAS = ("--schema=public", "--schema=api", "--schema=api_private")
RESTORE = ["pg_restore", *SCHEMAS, "--no-owner", "--no-acl", "--no-tablespaces"]


def pg(db, *args):
    # Keep credentials off argv and suppress diagnostics containing COPY data.
    env = {"PATH": os.environ["PATH"], "PGCONNECT_TIMEOUT": "15"}
    for field in ("host", "port", "user", "password"):
        env["PG" + field.upper()] = str(db[field])
    subprocess.run(args, env=env, check=True, stderr=subprocess.PIPE)


def dump(db, path, *options):
    flags = "-Fc --no-comments --no-acl --no-security-labels --no-publications --no-subscriptions --lock-wait-timeout=5s"
    pg(
        db,
        "pg_dump",
        *SCHEMAS,
        *flags.split(),
        "--exclude-table-data=api_private.detection_version",
        *options,
        "-f",
        path,
        db["dbname"],
    )


def restore(db, path, *options):
    # pg_restore --schema skips CREATE SCHEMA. Only create namespaces present
    # in this archive. On pre-v2 snapshots Alembic creates both instead.
    schemas = []
    if "--section=post-data" not in options:
        toc = subprocess.check_output(["pg_restore", "--list", path])
        schemas = re.findall(rb"(?m)^\d+; \d+ \d+ SCHEMA - (api|api_private) ", toc)
    if schemas:
        with connect(**db) as conn:
            for name in schemas:
                conn.execute(
                    sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(name.decode()))
                )
    pg(db, *RESTORE, "--exit-on-error", "-d", db["dbname"], *options, path)
    # --no-acl also drops the migration's restriction on this definer function.
    if schemas:
        with connect(**db) as conn:
            if conn.execute(
                "SELECT to_regprocedure('api_private.touch_detection()')"
            ).fetchone()[0]:
                conn.execute(
                    "REVOKE ALL ON FUNCTION api_private.touch_detection() FROM PUBLIC"
                )


def ddl_digest(path, *, skip_indexes=False):
    args = [*RESTORE, "--schema-only", "--file=-"]
    toc = None
    if skip_indexes:
        # Filter the archive inventory, never SQL text inside a function or trigger.
        toc = subprocess.check_output(["pg_restore", "--list", path])
        toc = re.sub(rb"(?m)^\d+; \d+ \d+ INDEX .*$", b"", toc)
        args.append("--use-list=/dev/stdin")
    ddl = subprocess.check_output([*args, path], input=toc)
    # Ignore pg_dump's random psql guard and client/server version banners.
    ddl = re.sub(
        rb"(?m)^(?:\\(?:un)?restrict \w+|-- Dumped (?:from|by) .*?)$", b"", ddl
    )
    return hashlib.sha256(ddl).hexdigest()


def copy_rows(src, dst):
    for table, query in projections(src):
        # Derive COPY columns from the explicit SQL projection, never the table.
        fields = src.execute(query + " LIMIT 0").description
        columns = sql.SQL(",").join(sql.Identifier(c.name) for c in fields)
        load = sql.SQL("COPY {} ({}) FROM STDIN").format(
            sql.Identifier(*table.split(".")), columns
        )
        with src.copy(f"COPY ({query}) TO STDOUT") as rows, dst.copy(load) as target:
            for block in rows:
                target.write(block)
        if src.rowcount != dst.rowcount:
            raise ValueError(f"Incomplete copy of {table}")

    dst.execute("""
        DO $$ DECLARE col record; BEGIN
            FOR col IN SELECT table_name, column_name,
                pg_get_serial_sequence(format('public.%I',table_name), column_name) AS seq
                FROM information_schema.columns WHERE table_schema='public'
                AND (column_default LIKE 'nextval(%' OR is_identity='YES')
            LOOP
                EXECUTE format('SELECT setval(%L, coalesce(max(%I),1), max(%I) IS NOT NULL) FROM public.%I',
                    col.seq, col.column_name, col.column_name, col.table_name);
            END LOOP;
        END $$;
    """)


def revision(cur):
    rows = cur.execute("SELECT version_num FROM public.alembic_version").fetchall()
    if len(rows) != 1 or not re.fullmatch(r"[a-zA-Z0-9_]{1,32}", rows[0][0]):
        raise ValueError("Expected exactly one Alembic revision")
    return rows[0][0]


def validate(db, *, full=False):
    with connect(**db) as conn, conn.cursor() as cur:
        result = {"revision": revision(cur)}
        for table in (
            *CORE,
            "hitl_request",
            "hitl_slick",
            "aoi",
            "aoi_chunks",
            "slick_to_aoi",
            "historical_run",
            *EMPTY,
        ):
            count = cur.execute(f'SELECT count(*) FROM public."{table}"').fetchone()[0]
            if (table in CORE and not count) or (table in EMPTY and count):
                raise ValueError(f"Unexpected row count for {table}")
            result[table] = count
        if full:
            invalid_profile = """
                num_nonnulls("firstName","lastName",organization,"organizationType",location) > 0
                OR (("emailVerified" IS NOT TRUE OR banned IS TRUE) AND role IS DISTINCT FROM 'user')"""
        else:
            invalid_profile = f"""
                role IS DISTINCT FROM ({ROLE})
                OR ("firstName","lastName",organization,"organizationType",location) IS DISTINCT FROM
                   ('Test','Staff','SkyTruth','["environmentalOrganization"]'::jsonb,'USA')"""
        cur.execute(f"""
            SELECT EXISTS (SELECT FROM users WHERE NOT ({STAFF}) OR ({invalid_profile})
                OR name IS NOT NULL OR image IS NOT NULL OR "emailConsent" IS NOT NULL
                OR "banReason" IS NOT NULL OR "banExpires" IS NOT NULL)
            OR EXISTS (SELECT FROM historical_run WHERE {not full}
                OR cli_command IS DISTINCT FROM 'redacted' OR geometry IS NOT NULL OR submission_error IS NOT NULL)
            OR EXISTS (SELECT FROM aoi WHERE type NOT IN ({PUBLIC_AOI_TYPES}))
            OR EXISTS (SELECT FROM aoi_i18n WHERE status <> 'published' OR updated_by IS NOT NULL)
            OR ({not full} AND EXISTS (
                SELECT FROM trigger WHERE trigger_logs <> 'redacted' OR trigger_type <> 'snapshot'))
            OR EXISTS (SELECT FROM orchestrator_run WHERE inference_run_logs <> 'redacted')
            OR EXISTS (SELECT FROM hitl_request WHERE escalation IS NOT NULL)
            OR EXISTS (SELECT FROM tag WHERE public IS NOT TRUE OR owner IS NOT NULL)
            OR EXISTS (SELECT FROM slick WHERE notes IS NOT NULL)
            OR EXISTS (SELECT FROM slick_to_source WHERE hitl_notes IS NOT NULL)
        """)
        if cur.fetchone()[0]:
            raise ValueError("Sample violates sanitization policy")
        return result


def check_scene_urls(db, endpoint):
    expected = scene_url_sql(endpoint)
    with connect(**db) as conn:
        if conn.execute(
            sql.SQL("""
                SELECT 1 FROM public.sentinel1_grd
                WHERE scene_id !~ '^[A-Za-z0-9_]+$' OR url IS DISTINCT FROM {}
                LIMIT 1
            """).format(expected)
        ).fetchone():
            raise ValueError("Unexpected STAGING scene URL")


def measure(db):
    with connect(**db) as conn:
        conn.execute("ANALYZE")
        size = conn.execute("SELECT pg_database_size(current_database())").fetchone()[0]
        print(f"{db['dbname']}: {size} database bytes")
        if size > MAX_DATABASE_BYTES:
            raise ValueError("TEST database exceeds size budget")


@contextmanager
def scratch_database():
    # Only the maintainer can reach this socket. No TCP listener or shared cluster.
    with tempfile.TemporaryDirectory() as root:
        data = os.path.join(root, "pg")
        init = "initdb -U postgres --auth-local=trust --auth-host=reject --encoding=UTF8 --locale=C --no-sync"
        subprocess.run(
            [*init.split(), "-D", data], stdout=subprocess.DEVNULL, check=True
        )
        ctl = ["pg_ctl", "-D", data, "-w"]
        options = f"-h '' -k {shlex.quote(root)} -p 5432"
        subprocess.run(
            [*ctl, "-o", options, "-l", os.path.join(root, "pg.log"), "start"],
            check=True,
        )
        try:
            db = dict(
                host=root, port=5432, user="postgres", password="", dbname="postgres"
            )
            with connect(**db) as conn:
                conn.execute("CREATE EXTENSION postgis")
            yield db
        finally:
            subprocess.run([*ctl, "-m", "fast", "stop"], check=True)


def build(prod, db, schema, approved):
    with connect(**prod) as source, source.cursor() as src:
        src.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        src.execute("SET LOCAL search_path=pg_catalog,public")
        src.execute("SET LOCAL lock_timeout='5s'")
        src.execute("SET LOCAL statement_timeout='120s'")
        version = revision(src)
        token = src.execute("SELECT pg_export_snapshot()").fetchone()[0]
        dump(prod, schema, "--schema-only", "--snapshot", token)
        digest = ddl_digest(schema)
        if digest != approved:
            raise ValueError(
                f"Review application DDL before export. Schema SHA256: {digest}"
            )
        restore(db, schema, "--section=pre-data")
        with connect(**db) as target, target.cursor() as dst:
            copy_rows(src, dst)
    # Install triggers and constraints only after loading historical associations.
    restore(db, schema, "--section=post-data")
    measure(db)
    counts = validate(db)
    if counts["revision"] != version or counts["orchestrator_run"] > RUN_LIMIT:
        raise ValueError("Unexpected baseline revision or run count")
    print(counts)
    return counts


def checksum(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def archives(bucket):
    files = bucket.list_blobs(prefix=f"{PREFIX}/")
    dumps = (blob for blob in files if KEY.fullmatch(blob.name))
    return sorted(dumps, key=lambda blob: blob.time_created, reverse=True)


def publish(bucket, path, counts):
    bucket.reload()
    iam = bucket.iam_configuration
    if (
        iam.public_access_prevention != "enforced"
        or not iam.uniform_bucket_level_access_enabled
    ):
        raise ValueError("Require a private bucket with uniform access")
    if path.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError("TEST archive exceeds size budget")
    now = datetime.now(timezone.utc)
    blob = bucket.blob(f"{PREFIX}/{now:%Y%m%dT%H%M%SZ}-{counts['revision']}.dump")
    # A single immutable upload publishes both manifest and data atomically.
    digest = checksum(path)
    blob.metadata = {"counts": json.dumps(counts), "sha256": digest}
    blob.upload_from_filename(str(path), if_generation_match=0, timeout=600)
    for old in archives(bucket)[2:]:
        old.delete(if_generation_match=old.generation)
    print(f"Published {blob.name} ({path.stat().st_size} bytes)")
    print(f"TEST_SNAPSHOT_SHA256={digest}")


def download(bucket, path, approved):
    # Only the TEST restore needs python-dateutil from requirements.txt.
    from dateutil.relativedelta import relativedelta

    # Metadata locates the file. Only the maintainer's independent digest authorizes it.
    blob = next(
        (b for b in archives(bucket) if (b.metadata or {}).get("sha256") == approved),
        None,
    )
    now = datetime.now(timezone.utc)
    if not blob or not (
        blob.time_created <= now <= blob.time_created + relativedelta(months=2)
    ):
        raise ValueError("Refresh and approve the TEST snapshot before deploying")
    counts = json.loads(blob.metadata["counts"])
    if (
        not 0 < blob.size <= MAX_ARCHIVE_BYTES
        or not 0 < counts["orchestrator_run"] <= RUN_LIMIT
    ):
        raise ValueError("Invalid TEST sample size")
    blob.download_to_filename(
        str(path), timeout=600, if_generation_match=blob.generation
    )
    if checksum(path) != approved:
        raise ValueError("Snapshot checksum mismatch")
    return counts


def bucket():
    return storage.Client().bucket(os.environ["TEST_SNAPSHOT_BUCKET"])
