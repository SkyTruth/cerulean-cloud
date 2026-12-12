"""Build a sanitized archive on a trusted runner. No PROD connections from TEST."""

import hashlib
import json
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psycopg2
from google.cloud import storage
from psycopg2 import sql

from .sample import RUN_LIMIT, projections

PREFIX = "cerulean/v1"
ARCHIVE_KEY = re.compile(rf"{PREFIX}/\d{{8}}T\d{{6}}Z-[a-zA-Z0-9_]+\.dump")
# A run count alone does not bound geometry, generated columns or index sizes.
MAX_ARCHIVE_BYTES = 1024**3
MAX_DATABASE_BYTES = 4 * 1024**3
CORE = (
    "orchestrator_run",
    "sentinel1_grd",
    "slick",
    "slick_to_source",
    "source",
)
OPTIONAL = ("aoi", "aoi_chunks", "slick_to_aoi", "hitl_request", "hitl_slick")
EMPTY = (
    "sessions",
    "accounts",
    "verifications",
    "aoi_user",
    "historical_run",
)


def pg_tool(command, db, *options):
    # Keep passwords out of argv and out of command errors. Don't pass ADC or
    # other credentials into PostgreSQL tools. Never log COPY data/SQL errors.
    env = {"PATH": os.environ["PATH"], "PGCONNECT_TIMEOUT": "15"}
    for key in ("host", "port", "user", "password", "dbname"):
        if key in db:
            env["PGDATABASE" if key == "dbname" else "PG" + key.upper()] = str(db[key])
    subprocess.run([command, *options], env=env, check=True, stderr=subprocess.PIPE)


def dump(db, archive, *options):
    pg_tool(
        "pg_dump",
        db,
        "-Fc",
        "-n",
        "public",
        "--no-comments",
        "--no-acl",
        "--no-security-labels",
        "--no-publications",
        "--no-subscriptions",
        "--lock-wait-timeout=5s",
        "-f",
        archive,
        *options,
    )


def restore(db, archive, *options):
    # The destination already has public and PostGIS. Filter out CREATE SCHEMA,
    # original owners and ACLs. The local validation and TEST use identical flags.
    pg_tool(
        "pg_restore",
        db,
        "--exit-on-error",
        "--no-owner",
        "--no-acl",
        "--no-tablespaces",
        "--schema=public",
        "-d",
        db["dbname"],
        *options,
        archive,
    )


def ddl_digest(archive):
    # Function bodies, defaults, etc. can contain arbitrary literals. Require an
    # approved schema before ANY data leaves the protected snapshot workflow.
    ddl = subprocess.check_output(
        [
            "pg_restore",
            "--schema=public",
            "--no-owner",
            "--no-acl",
            "--no-tablespaces",
            "--schema-only",
            "--file=-",
            archive,
        ]
    )
    # pg_dump adds a random psql guard and version banners to every rendering.
    ddl = re.sub(
        rb"(?m)^(?:\\(?:un)?restrict \w+|-- Dumped (?:from|by) .*?)$", b"", ddl
    )
    return hashlib.sha256(ddl).hexdigest()


def stream_table(worker, src, dst, table, columns, query):
    # Backpressure from the destination bounds memory. Even the full STAGING
    # history needs no row files, archive or second full-size scratch database.
    read_fd, write_fd = os.pipe()

    def export():
        with os.fdopen(write_fd, "wb") as writer:
            src.copy_expert(f"COPY ({query}) TO STDOUT", writer)

    with os.fdopen(read_fd, "rb") as reader:
        exported = worker.submit(export)
        dst.copy_expert(f'COPY "{table}" ({columns}) FROM STDIN', reader, size=65536)
    # EOF can also mean a source error. Never commit a partial stream.
    exported.result()
    if src.rowcount != dst.rowcount:
        raise ValueError(f"Row count mismatch for {table}")


def copy_sample(source, target, *, full_history=False):
    with (
        source.cursor() as src,
        target.cursor() as dst,
        ThreadPoolExecutor(1) as worker,
    ):
        for table, names, query in projections(src, full_history=full_history):
            columns = ",".join(f'"{name}"' for name in names)
            stream_table(worker, src, dst, table, columns, query)

        # A disabled example exercises subscription migrations without copying
        # users, filters, contact details or preferences from production.
        dst.execute("""
            INSERT INTO users (id,email)
              SELECT 1,'reviewer-1@example.invalid' WHERE NOT EXISTS (SELECT FROM users);
            INSERT INTO filter (id,url,name) VALUES (1,'https://example.invalid/','Sample');
            INSERT INTO subscription (id,"user",filter,frequency,active)
              SELECT 1,1,1,id,false FROM frequency WHERE short_name='DAILY';
        """)

        # Preserve explicit IDs, and allow subsequent migration/app INSERTs.
        dst.execute("""
            SELECT table_name, column_name, pg_get_serial_sequence(
                format('public.%I',table_name), column_name)
            FROM information_schema.columns
            WHERE table_schema='public' AND (column_default LIKE 'nextval(%' OR is_identity='YES')
        """)
        for table, column, seq in dst.fetchall():
            if seq:
                dst.execute(
                    sql.SQL(
                        "SELECT setval(%s, coalesce(max({0}),1), max({0}) IS NOT NULL) FROM public.{1}"
                    ).format(sql.Identifier(column), sql.Identifier(table)),
                    (seq,),
                )


def revision(cur):
    cur.execute("SELECT version_num FROM public.alembic_version")
    rows = cur.fetchall()
    if len(rows) != 1 or not re.fullmatch(r"[a-zA-Z0-9_]{1,32}", rows[0][0]):
        raise ValueError("Expected exactly one Alembic revision")
    return rows[0][0]


def validate(db):
    with closing(psycopg2.connect(**db)) as conn, conn.cursor() as cur:
        result = {"revision": revision(cur)}
        for table in CORE + OPTIONAL + EMPTY:
            cur.execute(f'SELECT count(*) FROM public."{table}"')
            count = cur.fetchone()[0]
            if (table in CORE and not count) or (table in EMPTY and count):
                raise ValueError(f"Unexpected row count for {table}")
            result[table] = count
        cur.execute("""
            SELECT EXISTS (SELECT FROM users WHERE email <> 'reviewer-' || id || '@example.invalid'
                OR name IS NOT NULL OR "firstName" IS NOT NULL OR "lastName" IS NOT NULL
                OR image IS NOT NULL OR organization IS NOT NULL OR location IS NOT NULL)
            OR (SELECT count(*) FROM filter) <> 1
            OR EXISTS (SELECT FROM filter WHERE url <> 'https://example.invalid/' OR name IS DISTINCT FROM 'Sample')
            OR (SELECT count(*) FROM subscription) <> 1
            OR EXISTS (SELECT FROM subscription WHERE active IS DISTINCT FROM false)
            OR EXISTS (SELECT FROM trigger WHERE trigger_logs <> 'redacted')
            OR EXISTS (SELECT FROM orchestrator_run WHERE inference_run_logs <> 'redacted')
            OR EXISTS (SELECT FROM hitl_request WHERE escalation IS NOT NULL)
            OR EXISTS (SELECT FROM aoi a JOIN aoi_type t ON a.type=t.id
                       WHERE t.short_name IS NULL OR t.short_name NOT IN ('EEZ','IHO','MPA'))
            OR EXISTS (SELECT FROM tag WHERE public IS NOT TRUE OR owner IS NOT NULL)
            OR EXISTS (SELECT FROM slick WHERE notes IS NOT NULL)
            OR EXISTS (SELECT FROM slick_to_source WHERE hitl_notes IS NOT NULL
                OR geojson_fc::jsonb <> '{"type":"FeatureCollection","features":[]}'::jsonb)
            OR EXISTS (SELECT FROM source_vessel WHERE ext_name IS NOT NULL OR flag IS NOT NULL)
            OR EXISTS (SELECT FROM source_infra WHERE ext_name IS NOT NULL OR mmsi IS NOT NULL
                OR operator IS NOT NULL)
            OR EXISTS (SELECT FROM source WHERE ext_id <> 'sample-' || id)
        """)
        if cur.fetchone()[0]:
            raise ValueError("Sample violates sanitization policy")
        return result


def analyze(db):
    # pg_dump does not carry the planner statistics that a backfill needs.
    with closing(psycopg2.connect(**db)) as conn, conn, conn.cursor() as cur:
        cur.execute("ANALYZE")


def database_size(db):
    with closing(psycopg2.connect(**db)) as conn, conn.cursor() as cur:
        cur.execute("SELECT pg_database_size(current_database())")
        return cur.fetchone()[0]


def load_baseline(prod, scratch, schema, approved, *, full_history=False):
    with closing(psycopg2.connect(**prod)) as source, source.cursor() as cur:
        source.set_session(isolation_level="REPEATABLE READ", readonly=True)
        cur.execute("SET LOCAL search_path = pg_catalog, public")
        cur.execute(
            "SET LOCAL statement_timeout = %s", ("2h" if full_history else "120s",)
        )
        cur.execute("SET LOCAL lock_timeout = '5s'")
        cur.execute("SELECT pg_export_snapshot()")
        snapshot = cur.fetchone()[0]
        initial = revision(cur)
        dump(prod, schema, "--schema-only", "--snapshot", snapshot)
        digest = ddl_digest(schema)
        if not approved or digest != approved:
            raise ValueError(
                f"Review public DDL before export. Schema SHA256: {digest}"
            )
        restore(scratch, schema, "--section=pre-data")
        with closing(psycopg2.connect(**scratch)) as conn, conn:
            copy_sample(source, conn, full_history=full_history)
    restore(scratch, schema, "--section=post-data")
    if full_history:
        analyze(scratch)
    counts = validate(scratch)
    if counts["revision"] != initial:
        raise ValueError("Unexpected baseline revision")
    return counts


def build(prod, scratch, archive, approved):
    counts = load_baseline(prod, scratch, archive.with_suffix(".schema"), approved)
    size = database_size(scratch)
    if counts["orchestrator_run"] > RUN_LIMIT or size > MAX_DATABASE_BYTES:
        raise ValueError(f"TEST sample exceeds budget ({size} database bytes)")
    dump(scratch, archive, "--exclude-table-data=public.spatial_ref_sys")
    print(f"TEST sample: {size} database bytes, {archive.stat().st_size} archive bytes")
    return counts


def checksum(archive):
    with archive.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def bucket():
    return storage.Client().bucket(os.environ["TEST_SNAPSHOT_BUCKET"])


def publish(archive, counts):
    target = bucket()
    target.reload()
    if (
        target.iam_configuration.public_access_prevention != "enforced"
        or not target.iam_configuration.uniform_bucket_level_access_enabled
    ):
        raise ValueError(
            "Require uniform bucket access and enforced public access prevention"
        )
    if archive.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError("TEST archive exceeds size budget")
    pointer = target.get_blob(f"{PREFIX}/latest.json")
    previous = json.loads(pointer.download_as_bytes())["key"] if pointer else None
    now = datetime.now(timezone.utc)
    key = f"{PREFIX}/{now:%Y%m%dT%H%M%SZ}-{counts['revision']}.dump"
    target.blob(key).upload_from_filename(
        str(archive), if_generation_match=0, timeout=600
    )
    manifest = dict(
        created=now.isoformat(),
        key=key,
        previous=previous,
        sha256=checksum(archive),
        counts=counts,
    )
    # Write the pointer last. A failed upload never supersedes a good snapshot.
    target.blob(f"{PREFIX}/latest.json").upload_from_string(
        json.dumps(manifest),
        content_type="application/json",
        if_generation_match=pointer.generation if pointer else 0,
    )
    print(f"Published {key} with {counts}")
    # Serialized publisher. Include abandoned uploads from failed publications.
    for blob in target.list_blobs(prefix=f"{PREFIX}/"):
        if ARCHIVE_KEY.fullmatch(blob.name) and blob.name not in (key, previous):
            blob.delete(if_generation_match=blob.generation)


def download(archive):
    source = bucket()
    manifest = json.loads(source.blob(f"{PREFIX}/latest.json").download_as_bytes())
    age = datetime.now(timezone.utc) - datetime.fromisoformat(manifest["created"])
    if not timedelta(0) <= age <= timedelta(days=14):
        raise ValueError("Refresh the TEST snapshot before deploying")
    if not ARCHIVE_KEY.fullmatch(manifest["key"]):
        raise ValueError("Invalid snapshot key")
    if not 0 < manifest["counts"]["orchestrator_run"] <= RUN_LIMIT:
        raise ValueError("Invalid TEST run count")
    blob = source.get_blob(manifest["key"])
    if not blob or not 0 < blob.size <= MAX_ARCHIVE_BYTES:
        raise ValueError("Missing or oversized TEST archive")
    blob.download_to_filename(
        str(archive), timeout=600, if_generation_match=blob.generation
    )
    if checksum(archive) != manifest["sha256"]:
        raise ValueError("Snapshot checksum mismatch")
    print(f"Restoring {manifest['key']}")
    return manifest["counts"]


def reader():
    return dict(
        host="127.0.0.1",
        port=5433,
        user="cerulean_snapshot_reader",
        dbname="cerulean-cloud-prod20240903-database",
        password=os.environ.pop("SNAPSHOT_READER_PASSWORD"),
    )


def main():
    prod = reader()
    scratch = dict(
        host="127.0.0.1",
        port=55432,
        user="postgres",
        dbname="snapshot_build",
        password=os.environ.pop("SCRATCH_PASSWORD"),
    )
    with tempfile.TemporaryDirectory() as directory:
        archive = Path(directory) / "sample.dump"
        counts = build(prod, scratch, archive, os.environ.get("APPROVED_SCHEMA_SHA256"))
        publish(archive, counts)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            f"{exc.cmd[0]} failed (exit {exc.returncode}). Check grants, extensions and schema in the protected environment."
        ) from None
    except psycopg2.Error as exc:
        raise SystemExit(
            f"Snapshot query failed ({exc.pgcode}, {exc.diag.table_name})"
        ) from None
