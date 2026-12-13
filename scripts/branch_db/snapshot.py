"""Build a sanitized sample from one approved, read-only PostgreSQL snapshot."""

import hashlib
import json
import os
import re
import shlex
import subprocess
import tempfile
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from google.cloud import storage
from psycopg import connect, sql

from .sample import ROLE, RUN_LIMIT, STAFF, projections

CORE = ("orchestrator_run", "sentinel1_grd", "slick", "slick_to_source", "source")
EMPTY = (
    "sessions accounts verifications historical_run aoi aoi_user aoi_chunks aoi_i18n slick_to_aoi"
).split()
MAX_ARCHIVE_BYTES, MAX_DATABASE_BYTES = 1024**3, 4 * 1024**3
PREFIX = "cerulean/v4"
KEY = re.compile(rf"{PREFIX}/\d{{8}}T\d{{6}}Z-\w+\.dump")
RESTORE = "pg_restore --schema=public --no-owner --no-acl --no-tablespaces".split()


def pg(db, *args):
    # Keep credentials off argv and suppress diagnostics containing COPY data.
    env = {"PATH": os.environ["PATH"], "PGCONNECT_TIMEOUT": "15"}
    for field in ("host", "port", "user", "password"):
        env["PG" + field.upper()] = str(db[field])
    subprocess.run(args, env=env, check=True, stderr=subprocess.PIPE)


def dump(db, path, *options):
    flags = "-Fc -n public --no-comments --no-acl --no-security-labels --no-publications --no-subscriptions --lock-wait-timeout=5s"
    pg(db, "pg_dump", *flags.split(), *options, "-f", path, db["dbname"])


def restore(db, path, *options):
    pg(db, *RESTORE, "--exit-on-error", "-d", db["dbname"], *options, path)


def ddl_digest(path):
    ddl = subprocess.check_output([*RESTORE, "--schema-only", "--file=-", path])
    # Ignore pg_dump's random psql guard and client/server version banners.
    ddl = re.sub(
        rb"(?m)^(?:\\(?:un)?restrict \w+|-- Dumped (?:from|by) .*?)$", b"", ddl
    )
    return hashlib.sha256(ddl).hexdigest()


def copy_rows(src, dst, full):
    for table, query in projections(src, full):
        # Derive COPY columns from the explicit SQL projection, never the table.
        fields = src.execute(query + " LIMIT 0").description
        columns = sql.SQL(",").join(sql.Identifier(c.name) for c in fields)
        load = sql.SQL("COPY {} ({}) FROM STDIN").format(sql.Identifier(table), columns)
        with src.copy(f"COPY ({query}) TO STDOUT") as rows, dst.copy(load) as target:
            for block in rows:
                target.write(block)
        if src.rowcount != dst.rowcount:
            raise ValueError(f"Incomplete copy of {table}")

    dst.execute("""
        INSERT INTO filter (id,url,name) VALUES (1,'https://example.invalid/','Sample');
        WITH sample_user AS (
            INSERT INTO users (id,email,role)
            SELECT id,'reviewer-' || id || '@example.invalid','user'
            FROM (SELECT coalesce(max(id),0)+1 AS id FROM users) next_user RETURNING id)
        INSERT INTO subscription (id,"user",filter,frequency,active)
            SELECT 1,sample_user.id,1,frequency.id,false FROM sample_user,frequency WHERE short_name='DAILY';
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


def validate(db):
    with connect(**db) as conn, conn.cursor() as cur:
        result = {"revision": revision(cur)}
        for table in (*CORE, "hitl_request", "hitl_slick", *EMPTY):
            count = cur.execute(f'SELECT count(*) FROM public."{table}"').fetchone()[0]
            if (table in CORE and not count) or (table in EMPTY and count):
                raise ValueError(f"Unexpected row count for {table}")
            result[table] = count
        cur.execute(f"""
            SELECT EXISTS (SELECT FROM users WHERE (NOT ({STAFF}) AND email <> 'reviewer-' || id || '@example.invalid')
                OR role IS DISTINCT FROM ({ROLE})
                OR name IS NOT NULL OR "firstName" IS NOT NULL OR "lastName" IS NOT NULL
                OR image IS NOT NULL OR organization IS NOT NULL OR location IS NOT NULL
                OR "organizationType" IS NOT NULL OR "emailConsent" IS TRUE OR "banReason" IS NOT NULL)
            OR (SELECT count(*) FROM filter) <> 1
            OR EXISTS (SELECT FROM filter WHERE url <> 'https://example.invalid/' OR name IS DISTINCT FROM 'Sample')
            OR (SELECT count(*) FROM subscription) <> 1
            OR EXISTS (SELECT FROM subscription s JOIN users u ON u.id=s."user"
                       WHERE s.active IS DISTINCT FROM false OR {STAFF})
            OR EXISTS (SELECT FROM trigger WHERE trigger_logs <> 'redacted')
            OR EXISTS (SELECT FROM orchestrator_run WHERE inference_run_logs <> 'redacted')
            OR EXISTS (SELECT FROM hitl_request WHERE escalation IS NOT NULL)
            OR EXISTS (SELECT FROM tag WHERE public IS NOT TRUE OR owner IS NOT NULL)
            OR EXISTS (SELECT FROM slick WHERE notes IS NOT NULL)
            OR EXISTS (SELECT FROM slick_to_source WHERE hitl_notes IS NOT NULL
                OR geojson_fc::jsonb <> '{{"type":"FeatureCollection","features":[]}}'::jsonb)
            OR EXISTS (SELECT FROM source_vessel WHERE ext_name IS NOT NULL OR flag IS NOT NULL)
            OR EXISTS (SELECT FROM source_infra WHERE ext_name IS NOT NULL OR mmsi IS NOT NULL
                OR operator IS NOT NULL)
            OR EXISTS (SELECT FROM source WHERE ext_id <> 'sample-' || id)
        """)
        if cur.fetchone()[0]:
            raise ValueError("Sample violates sanitization policy")
        return result


def measure(db, *, full=False):
    with connect(**db) as conn:
        conn.execute("ANALYZE")
        size = conn.execute("SELECT pg_database_size(current_database())").fetchone()[0]
        print(f"{db['dbname']}: {size} database bytes")
        if not full and size > MAX_DATABASE_BYTES:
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


def build(prod, db, schema, approved, *, full=False):
    with connect(**prod) as source, source.cursor() as src:
        src.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        src.execute("SET LOCAL search_path=pg_catalog,public")
        src.execute("SET LOCAL lock_timeout='5s'")
        timeout = "2h" if full else "120s"
        src.execute(f"SET LOCAL statement_timeout='{timeout}'")
        version = revision(src)
        token = src.execute("SELECT pg_export_snapshot()").fetchone()[0]
        dump(prod, schema, "--schema-only", "--snapshot", token)
        digest = ddl_digest(schema)
        if digest != approved:
            raise ValueError(
                f"Review public DDL before export. Schema SHA256: {digest}"
            )
        restore(db, schema, "--section=pre-data")
        with connect(**db) as target, target.cursor() as dst:
            copy_rows(src, dst, full)
    # Install triggers and constraints only after loading historical associations.
    restore(db, schema, "--section=post-data")
    measure(db, full=full)
    counts = validate(db)
    if counts["revision"] != version or (
        not full and counts["orchestrator_run"] > RUN_LIMIT
    ):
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
    # Metadata locates the file. Only the maintainer's independent digest authorizes it.
    blob = next(
        (b for b in archives(bucket) if (b.metadata or {}).get("sha256") == approved),
        None,
    )
    now = datetime.now(timezone.utc)
    if not blob or not timedelta(0) <= now - blob.time_created <= timedelta(days=14):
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
