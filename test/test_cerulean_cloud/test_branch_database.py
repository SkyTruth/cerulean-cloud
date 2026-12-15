"""Exercise the real PostGIS schema, dump, migration and cleanup on local databases."""

import shutil
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import httpx
import psycopg
import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from PIL import Image

from scripts.branch_db import deploy, restore, snapshot
from stack import branch_database

BASE = "9c73b5c1d2e4"  # Last revision before mandatory column labels.
BRANCH = "ceru_test_123_1"
TILER = "https://test123.execute-api.eu-central-1.amazonaws.com"
STAGING_TILER = "https://stage123.execute-api.eu-central-1.amazonaws.com"
TILE_URL = (
    TILER
    + "/tiles/WebMercatorQuad/{z}/{x}/{y}?scene_id=scene&bands=vv&scale=1&rescale=0,255"
)


@pytest.fixture
def database(postgresql, monkeypatch):
    info = postgresql.info
    db = deploy.local(info.port, info.user, "local", info.dbname)
    monkeypatch.setenv(
        "DB_URL", "postgresql://{user}@{host}:{port}/{dbname}".format(**db)
    )
    geojson = """{"type":"FeatureCollection","features":[{"type":"Feature",
      "properties":{"GEONAME":"Test","MRGID":123,"SOVEREIGN1":"Testland","SOVEREIGN2":null,
        "NAME":"Test","WDPAID":1,"DESIG":"test","DESIG_TYPE":"test","STATUS_YR":2020,
        "MANG_AUTH":"test","PARENT_ISO":"TST"},
      "geometry":{"type":"Polygon","coordinates":[[[-1,-1],[-1,1],[1,1],[1,-1],[-1,-1]]]}}]}"""
    monkeypatch.setattr(
        httpx, "get", Mock(return_value=httpx.Response(200, text=geojson))
    )
    return db


def test_blank_upgrade(database, postgresql):
    # Inspect real columns after each revision so raw SQL and SQLAlchemy follow the same rule.
    def unclassified():
        rows = postgresql.execute("""
            SELECT c.relname, a.attname, c.oid, a.attnum
            FROM pg_class c JOIN pg_attribute a ON a.attrelid=c.oid
            WHERE c.relnamespace='public'::regnamespace AND c.relkind IN ('r','p','m','f')
              AND a.attnum>0 AND NOT a.attisdropped
              AND coalesce(col_description(c.oid,a.attnum),'') NOT IN
                  ('needs-sanitization: true','needs-sanitization: false')
        """)
        return set(rows)

    config = Config("alembic.ini")
    scripts = ScriptDirectory("alembic")
    postgresql.autocommit = True
    command.upgrade(config, BASE)
    previous = unclassified()
    for rev in reversed(list(scripts.iterate_revisions("head", BASE))):
        command.upgrade(config, rev.revision)
        current = unclassified()
        missing = [f"{t}.{c}" for t, c, *_ in current - previous]
        assert not missing, (
            f"{rev.revision} needs-sanitization: true or false required for {missing}"
        )
        previous = current
    assert snapshot.revision(postgresql.cursor()) == scripts.get_current_head()


@pytest.fixture
def history(database, postgresql, tmp_path, monkeypatch, request):
    command.upgrade(Config("alembic.ini"), BASE)
    postgresql.autocommit = True
    postgresql.execute("""
        INSERT INTO users (id,email,"emailVerified",banned,role,name) VALUES
            (11,'reviewer@skytruth.org',true,false,'skytruth','private'),
            (12,'no-reviews@SkyTruth.org',true,NULL,'user',NULL),
            (13,'banned@skytruth.org',true,true,'admin',NULL),
            (14,'unverified@skytruth.org',false,false,'admin',NULL),
            (9876,'pii@skytruth.org.example',true,false,'admin','private');
        INSERT INTO sessions ("userId", "expiresAt", token) VALUES (9876,now(),'secret');
        INSERT INTO trigger (trigger_logs,trigger_type) VALUES
            ('https://logs.example.invalid/?run=1&project=prod','SNS_TOPIC'),
            ('unlinked log','LEGACY');
        INSERT INTO sentinel1_grd (scene_id,start_time,end_time,url,geometry)
            VALUES ('scene',now(),now(),'private','POLYGON((0 0,1 0,1 1,0 0))');
        INSERT INTO orchestrator_run (inference_start_time,inference_end_time,inference_run_logs,geometry,trigger,model,sentinel1_grd)
            SELECT now(),now(),'private',geometry,1,1,id FROM sentinel1_grd CROSS JOIN generate_series(1,1101);
        INSERT INTO slick (slick_timestamp,geometry,active,orchestrator_run,inference_idx,cls,notes)
            VALUES (now(),'MULTIPOLYGON(((0 0,1 0,1 1,0 0)))',false,1,1,1,'private');
        INSERT INTO hitl_request (slick,"user",escalation) VALUES (1,9876,'private');
        INSERT INTO hitl_request (slick,"user",escalation) VALUES (1,11,'private');
        INSERT INTO hitl_slick (slick,"user",cls,is_duplicate) VALUES (1,11,1,true),(1,9876,1,false);
        INSERT INTO source (id,type,ext_id) VALUES (808,1,'123456789'),(809,1,'unassociated'),
            (810,2,'platform'),(811,3,'dark'),(812,4,'seep');
        INSERT INTO source_vessel (source_id,ext_name,ext_shiptype,flag) VALUES (808,'Vessel','Tanker','TST');
        INSERT INTO source_infra VALUES (810,'POINT(2 3)','Rig','Company','TST','2001-01-01','active',now(),now(),'123');
        INSERT INTO source_dark VALUES (811,'POINT(4 5)','scene',22,0.7);
        INSERT INTO source_natural VALUES (812,'POINT(6 7)');
        INSERT INTO slick_to_source (slick,source,active,geometry,geojson_fc,git_hash,git_tag,hitl_user,hitl_verification,hitl_notes)
            SELECT 1,id,true,'POINT(8 9)','{"features":[{"id":1}]}','abc','v1',
                   CASE WHEN id=808 THEN 11 ELSE 9876 END,id=808,'private' FROM source WHERE id<>809;
        INSERT INTO source_to_tag (source_ext_id,source_type,tag)
            SELECT '123456789',1,id FROM tag;
        UPDATE orchestrator_run SET asa_batch_queued_at='2020-02-03' WHERE id=1;
        INSERT INTO aoi (type,name,geometry)
            SELECT id,'private','MULTIPOLYGON(((0 0,1 0,1 1,0 0)))' FROM aoi_type WHERE short_name='USER';
        INSERT INTO aoi (type,name,geometry)
            SELECT id,n,'MULTIPOLYGON(((5 5,6 5,6 6,5 5)))'
            FROM aoi_type CROSS JOIN unnest(ARRAY['unlinked','owned']) n WHERE short_name='EEZ';
        INSERT INTO aoi_user (aoi_id,"user") SELECT id,9876 FROM aoi WHERE name='owned';
        INSERT INTO slick_to_aoi SELECT 1,id FROM aoi WHERE name IN ('private','owned');
        INSERT INTO aoi_i18n (aoi_id,locale,name,source_checksum,updated_by)
            SELECT id,'es',name,'checksum',9876 FROM aoi;
        UPDATE slick SET create_time='2020-02-03' WHERE id=1;
        UPDATE layer SET source_url='https://example.com/?token=private' WHERE short_name='VV';
        ALTER TABLE slick ADD COLUMN unexpected_text text;
        UPDATE slick SET unexpected_text='private';
    """)
    # Roles are cluster-wide and the pytest server outlives individual databases.
    if not postgresql.execute(
        "SELECT FROM pg_roles WHERE rolname='cerulean_snapshot_reader'"
    ).fetchall():
        postgresql.execute(
            "CREATE ROLE cerulean_snapshot_reader LOGIN; CREATE ROLE cerulean_test_branch LOGIN"
        )
    if getattr(request, "param", None) == "prod":
        postgresql.execute("""
            DROP TABLE source_natural;
            ALTER TABLE users ALTER COLUMN "emailConsent" SET DEFAULT false;
            CREATE TABLE asa_backfill_receipt_20261120_pre2023 (id bigint);
        """)
    postgresql.execute(Path("scripts/branch_db/reader.sql").read_text())
    reader = dict(database, user="cerulean_snapshot_reader")
    schema = tmp_path / "prod.schema"
    snapshot.dump(reader, schema, "--schema-only")
    # A branch migration that only succeeds against populated history.
    versions = tmp_path / "alembic/versions"
    versions.mkdir(parents=True)
    for rev in ScriptDirectory("alembic").iterate_revisions(BASE, "base"):
        shutil.copy(rev.path, versions)
    shutil.copy("alembic/env.py", versions.parent)
    shutil.copy("alembic.ini", tmp_path)
    (versions / "feature.py").write_text(f"""
from alembic import op
revision = 'feature'
down_revision = '{BASE}'
def upgrade():
    assert op.get_bind().exec_driver_sql("UPDATE slick SET active=true WHERE id=1").rowcount == 1
""")
    monkeypatch.chdir(tmp_path)
    return reader, schema, snapshot.ddl_digest(schema)


def check_copy(db, original):
    assert db.execute("SELECT id,email,role FROM users ORDER BY id").fetchall() == [
        (11, "reviewer@skytruth.org", "admin"),
        (12, "no-reviews@SkyTruth.org", "admin"),
        (13, "banned@skytruth.org", "user"),
        (14, "unverified@skytruth.org", "user"),
    ]
    for table in ("hitl_request", "hitl_slick"):
        assert db.execute(f'SELECT "user" FROM {table}').fetchall() == [(11,)]
    assert db.execute(
        "SELECT hitl_user FROM slick_to_source ORDER BY source"
    ).fetchall() == [(11,), (None,), (None,), (None,)]
    for table in (
        "source_vessel",
        "source_infra",
        "source_dark",
        "source_natural",
        "aoi_type",
        "source_type",
    ):
        if (
            table == "source_natural"
            and not original.execute(
                "SELECT to_regclass('public.source_natural')"
            ).fetchone()[0]
        ):
            assert db.execute(
                "SELECT to_regclass('public.source_natural')"
            ).fetchone() == (None,)
            continue
        query = f"SELECT * FROM {table} ORDER BY 1"
        assert db.execute(query).fetchall() == original.execute(query).fetchall()
    assert db.execute(
        "SELECT DISTINCT source_ext_id FROM source_to_tag"
    ).fetchall() == [("123456789",)]
    assert db.execute(
        "SELECT count(*) FROM aoi_i18n WHERE name='Test' AND updated_by IS NULL"
    ).fetchone() == (3,)
    for table in ("aoi_eez", "aoi_mpa", "aoi_iho"):
        assert db.execute(f"SELECT count(*) FROM {table}").fetchone() == (1,)


@pytest.fixture
def published_sample(postgresql, history, tmp_path, monkeypatch):
    reader, schema, approved = history
    admin = postgresql
    # Only the 100 most recent of these 120 slicks qualify for the priority sample.
    admin.execute("""
        INSERT INTO slick (slick_timestamp,geometry,active,orchestrator_run,inference_idx,cls)
        SELECT now(),'MULTIPOLYGON(((0 0,1 0,1 1,0 0)))',true,r.id,n,1
        FROM orchestrator_run r CROSS JOIN generate_series(2,3) n
        WHERE r.id BETWEEN 101 AND 160 ORDER BY r.id,n
    """)
    archive = tmp_path / "sample.dump"
    with snapshot.scratch_database() as scratch:
        with psycopg.connect(**scratch) as db:
            assert db.execute("SHOW listen_addresses").fetchone() == ("",)
        with pytest.raises(ValueError, match="Review public DDL"):
            snapshot.build(reader, scratch, schema, "wrong")
        counts = snapshot.build(reader, scratch, schema, approved)
        with psycopg.connect(**scratch) as db:
            assert db.execute(
                "SELECT trigger_type,trigger_logs FROM trigger"
            ).fetchall() == [("snapshot", "redacted")]
            assert db.execute("SELECT url FROM sentinel1_grd").fetchone() == (
                "https://example.invalid/scene/1",
            )
        assert counts["orchestrator_run"] == 1000 and counts["slick"] == 101
        assert counts["aoi"] == counts["aoi_chunks"] == 3
        assert counts["slick_to_aoi"] == 3 * counts["slick"]
        assert counts["source"] == 4
        snapshot.dump(scratch, archive, "--exclude-table-data=public.spatial_ref_sys")
    assert not Path(scratch["host"]).exists()
    bucket = Mock()
    bucket.iam_configuration.public_access_prevention = "enforced"
    bucket.list_blobs.return_value = []
    snapshot.publish(bucket, archive, counts)
    blob = bucket.blob.return_value
    blob.name = bucket.blob.call_args.args[0]
    blob.time_created = datetime.now(timezone.utc)
    blob.size = archive.stat().st_size
    monkeypatch.setenv("TEST_SNAPSHOT_SHA256", snapshot.checksum(archive))
    published = archive.read_bytes()
    archive.unlink()
    blob.download_to_filename.side_effect = lambda path, **kw: Path(path).write_bytes(
        published
    )
    bucket.list_blobs.return_value = [blob]
    monkeypatch.setattr(snapshot, "bucket", lambda: bucket)
    monkeypatch.setattr(deploy, "pulumi", Mock(return_value=TILER + "/"))
    return archive, counts, blob


def test_isolation(database, postgresql, published_sample):
    admin = postgresql
    archive, counts, _ = published_sample
    deploy.isolate(admin, database, BRANCH, "x" * 32, archive)
    assert admin.execute("SELECT active,notes FROM slick WHERE id=1").fetchone() == (
        False,
        "private",
    )
    branch = dict(database, dbname=BRANCH, user=deploy.BRANCH_ROLE, password="x" * 32)
    with psycopg.connect(**branch, autocommit=True) as db:
        check_copy(db, admin)
        assert db.execute("SELECT url FROM sentinel1_grd").fetchone() == (TILE_URL,)
        assert deploy.restore_scene_urls(db, TILER) == 0
        with pytest.raises(ValueError, match="TiTiler"):
            deploy.restore_scene_urls(db, TILER + "?token=private")
        assert snapshot.revision(db.cursor()) == "feature"
        with pytest.raises(ValueError, match="manifest"):
            deploy.upgrade(branch, counts)
        db.execute("UPDATE alembic_version SET version_num='absent'")
        with pytest.raises(ValueError, match="Unknown snapshot"):
            deploy.upgrade(branch, dict(counts, revision="absent"))
        result = db.execute("""
            SELECT k.active AND unexpected_text IS NULL
              AND k.create_time='2020-02-03'
              AND (SELECT asa_batch_queued_at='2020-02-03' FROM orchestrator_run WHERE id=1)
              AND (SELECT source_url IS NULL FROM layer WHERE short_name='VV')
              AND (SELECT source_url IS NOT NULL FROM layer WHERE short_name='INFRA')
              AND s.ext_id::int=123456789 AND a.git_hash='abc' AND a.git_tag='v1'
              AND ST_AsText(a.geometry)='POINT(8 9)' AND a.geojson_fc->'features'->0->>'id'='1'
              AND (SELECT count(*) FROM source_to_tag)=2 AND (SELECT count(*) FROM tag)=2
              AND EXISTS (SELECT FROM pg_trigger WHERE tgname='slick_before_trigger')
            FROM slick k JOIN slick_to_source a ON a.slick=k.id JOIN source s ON s.id=a.source
            WHERE s.id=808
        """)
        assert result.fetchone() == (True,)
        db.execute("UPDATE users SET role='admin' WHERE id=14")
        with pytest.raises(ValueError, match="sanitization"):
            snapshot.validate(branch)
        next_id = db.execute("SELECT max(id)+1 FROM users").fetchone()
        assert (
            db.execute(
                "INSERT INTO users(email) VALUES ('new@example.invalid') RETURNING id"
            ).fetchone()
            == next_id
        )
        deploy.maintain(admin, "shared", retire=True)
        assert not db.closed
    exists = "SELECT 1 FROM pg_database WHERE datname=%s"
    deploy.maintain(admin, BRANCH)
    assert admin.execute(exists, (BRANCH,)).fetchone()
    deploy.maintain(admin, "shared")
    assert not admin.execute(exists, (BRANCH,)).fetchone()


@pytest.mark.parametrize("history", ["prod"], indirect=True)
def test_shared_reset(database, postgresql, published_sample):
    archive, _, blob = published_sample
    # Local PostGIS installation requires superuser.
    postgresql.execute('CREATE ROLE "cerulean-cloud-test-database" LOGIN SUPERUSER')
    postgresql.execute('CREATE DATABASE "cerulean-cloud-test-database"')
    admin = dict(database, user=deploy.SHARED, dbname="postgres")
    live = dict(admin, dbname=deploy.SHARED)
    with psycopg.connect(**admin, autocommit=True) as conn:

        def run(confirmation, serving="shared"):
            deploy.shared(conn, admin, serving, confirmation, archive)

        with psycopg.connect(**live, autocommit=True) as old:
            old.execute("CREATE TABLE old_data (id integer)")
            with pytest.raises(ValueError, match="shared TEST"):
                run("RESET SHARED TEST", BRANCH)
            with pytest.raises(ValueError):
                run("reset")
            manifest = blob.metadata["counts"]
            blob.metadata["counts"] = '{"orchestrator_run": 1}'
            with pytest.raises(ValueError, match="manifest"):
                run("RESET SHARED TEST")
            blob.metadata["counts"] = manifest
            old.execute("SELECT * FROM old_data")
            run("RESET SHARED TEST")
        with psycopg.connect(**live) as new:
            assert new.execute("SELECT url FROM sentinel1_grd").fetchone() == (
                TILE_URL,
            )
            runs = new.execute("SELECT count(*) FROM orchestrator_run").fetchone()
            assert runs == (1000,)
            with pytest.raises(ValueError, match="previous"):
                run("RESET SHARED TEST")
            with pytest.raises(psycopg.errors.ObjectInUse):
                run("ROLLBACK SHARED TEST")
            assert snapshot.revision(new.cursor()) == "feature"
        run("ROLLBACK SHARED TEST")
        with psycopg.connect(**live) as old:
            old.execute("SELECT * FROM old_data")
        run("DELETE TEST BACKUP")
        with pytest.raises(ValueError, match="offline"):
            run("DELETE TEST BACKUP")
    postgresql.execute('DROP DATABASE "cerulean-cloud-test-database"')
    postgresql.execute('DROP ROLE "cerulean-cloud-test-database"')


@pytest.mark.parametrize(
    "history,fail_after_swap", [("fresh", True), ("prod", False)], indirect=["history"]
)
def test_staging(database, postgresql, history, fail_after_swap, monkeypatch):
    reader, schema, approved = history
    monkeypatch.setenv("STAGING_REFRESH_TITILER_URL", STAGING_TILER)
    monkeypatch.setattr(
        deploy, "pulumi", Mock(side_effect=AssertionError("TEST stack access"))
    )
    postgresql.execute('CREATE ROLE "cerulean-cloud-staging-database" LOGIN SUPERUSER')
    admin = dict(database, user=deploy.STAGING_LIVE, dbname="postgres")

    def run(action, digest=approved, key="fixture"):
        with psycopg.connect(**admin, autocommit=True) as conn:
            if action == "promote":
                # Simulate autovacuum during the swap while retaining real client sessions.
                conn.execute("""
                    CREATE TEMP VIEW pg_stat_activity AS
                    SELECT datname, backend_type FROM pg_catalog.pg_stat_activity
                    UNION ALL SELECT 'ceru_staging_candidate', 'autovacuum worker'
                """)
            deploy.staging(conn, admin, action, schema, reader, digest, tiler_key=key)

    postgresql.execute(
        'CREATE DATABASE "cerulean-cloud-staging-database" OWNER "cerulean-cloud-staging-database"'
    )
    live = dict(admin, dbname=deploy.STAGING_LIVE)
    candidate = dict(admin, dbname=deploy.STAGING_CANDIDATE)
    with pytest.raises(ValueError, match="Review public DDL"):
        run("prepare", "wrong")
    postgresql.execute("CREATE DATABASE ceru_staging_candidate")
    with pytest.raises(ValueError, match="validated"):
        run("discard")
    deploy.mark(postgresql, deploy.STAGING_CANDIDATE, deploy.STAGING_BUILDING)
    run("discard")
    run("prepare")
    counts = snapshot.validate(candidate, full=True)
    with pytest.raises(ValueError, match="sanitization"):
        snapshot.validate(candidate)
    triggers = "SELECT * FROM trigger ORDER BY id"
    original_triggers = postgresql.execute(triggers).fetchall()
    with psycopg.connect(**candidate) as data:
        assert data.execute(triggers).fetchall() == original_triggers
        assert data.execute("SELECT url FROM sentinel1_grd").fetchone() == (
            TILE_URL.replace(TILER, STAGING_TILER),
        )
        assert data.execute('SELECT count("emailConsent") FROM users').fetchone() == (
            0,
        )
    assert counts["orchestrator_run"] == 1101 and counts["source"] == 5
    assert counts["aoi"] == 4 and counts["aoi_chunks"] == counts["slick_to_aoi"] == 3
    with pytest.raises(psycopg.errors.DuplicateDatabase):
        run("prepare")
    with pytest.raises(ValueError, match="offline predecessor"):
        run("remove-retired")
    with psycopg.connect(**live, autocommit=True) as db:
        db.execute(
            "CREATE TABLE alembic_version(version_num text); INSERT INTO alembic_version VALUES ('old')"
        )
        with pytest.raises(ValueError, match="Deploy main"):
            run("promote")
        db.execute("UPDATE alembic_version SET version_num='feature'")
        with pytest.raises(ValueError, match="TiTiler key"):
            run("promote", key="")
        with psycopg.connect(**candidate, autocommit=True) as data:
            data.execute("UPDATE users SET name='private'")
            with pytest.raises(ValueError, match="sanitization"):
                run("promote")
            data.execute("UPDATE users SET name=NULL")
            data.execute("UPDATE sentinel1_grd SET url=%s", (TILE_URL,))
            with pytest.raises(ValueError, match="STAGING scene URL"):
                run("promote")
            data.execute(
                "UPDATE sentinel1_grd SET url=%s",
                (TILE_URL.replace(TILER, STAGING_TILER),),
            )
        request = httpx.Request("GET", STAGING_TILER)

        def tile_response(image):
            tile = BytesIO()
            image.save(tile, format="JPEG")
            return httpx.Response(200, content=tile.getvalue(), request=request)

        success = tile_response(Image.linear_gradient("L"))
        failure = httpx.Response(403, request=request)
        httpx.get.return_value = failure
        with pytest.raises(httpx.HTTPStatusError):
            run("promote")
        httpx.get.return_value = tile_response(Image.new("L", (256, 256)))
        with pytest.raises(ValueError, match="Blank STAGING"):
            run("promote")
        httpx.get.return_value = success
        with pytest.raises(ValueError, match="Drain STAGING"):
            run("promote")
        assert db.execute("SELECT to_regclass('slick')").fetchone() == (None,)
    httpx.get.reset_mock()
    if fail_after_swap:
        httpx.get.side_effect = [success, failure]
        with pytest.raises(RuntimeError, match="swap committed"):
            run("promote")
    else:
        run("promote")
    assert httpx.get.call_count == 2
    for call in httpx.get.call_args_list:
        assert call.args[0].startswith(STAGING_TILER + "/tiles/WebMercatorQuad/11/")
        assert "scene_id=scene&bands=vv" in call.args[0]
        assert call.kwargs["headers"]["Authorization"] == "Bearer fixture"
        assert not call.kwargs["follow_redirects"]
    assert snapshot.validate(live, full=True) == dict(counts, revision="feature")
    with psycopg.connect(**live) as db:
        check_copy(db, postgresql)
        assert db.execute(triggers).fetchall() == original_triggers
        assert db.execute(
            "SELECT count(*) FROM aoi_i18n WHERE name='unlinked'"
        ).fetchone() == (1,)
    assert not postgresql.execute(
        "SELECT datallowconn FROM pg_database WHERE datname=%s",
        (deploy.STAGING_RETIRED,),
    ).fetchone()[0]
    with pytest.raises(ValueError, match="offline STAGING"):
        run("prepare")
    run("remove-retired")
    postgresql.execute('DROP DATABASE "cerulean-cloud-staging-database"')
    postgresql.execute('DROP ROLE "cerulean-cloud-staging-database"')


def test_selection_and_target_guards(monkeypatch):
    for login, target in [
        (deploy.SHARED, deploy.STAGING_CANDIDATE),
        (deploy.STAGING_LIVE, deploy.TEST_CANDIDATE),
        (deploy.STAGING_LIVE, deploy.STAGING_LIVE),
    ]:
        with pytest.raises(ValueError, match="migration target"):
            deploy.upgrade(deploy.local(5434, login, "fixture", target), {})
    diff = Mock(side_effect=[b"", b"", b"", b"", b"added", b"modified"])
    monkeypatch.setattr(branch_database, "check_output", diff)
    assert not branch_database.isolation_required()
    assert branch_database.isolation_required(force=True)
    assert branch_database.isolation_required()
    with pytest.raises(ValueError, match="add a new revision"):
        branch_database.isolation_required()
    for stack, name in [
        ("prod20240903", BRANCH),
        ("staging", BRANCH),
        ("test", "shared"),
        ("test", BRANCH + ";"),
        ("test", "ceru_test_1_0"),
    ]:
        with pytest.raises(ValueError):
            deploy.check_target(stack, name, "x" * 32)
    monkeypatch.setenv(
        "TEST_INSTANCE",
        "cerulean-338116:europe-west1:cerulean-cloud-prod20240903-database-instance-x",
    )
    with pytest.raises(ValueError, match="Unexpected TEST"):
        deploy.run("expire", Path("."))
    for ref, event, attempt in [
        ("feature", "workflow_dispatch", "1"),
        ("main", "schedule", "1"),
        ("main", "workflow_dispatch", "2"),
    ]:
        monkeypatch.setenv("GITHUB_REF", f"refs/heads/{ref}")
        monkeypatch.setenv("GITHUB_EVENT_NAME", event)
        monkeypatch.setenv("GITHUB_RUN_ATTEMPT", attempt)
        for action in ("shared", "promote", "discard", "remove-retired"):
            with pytest.raises(ValueError, match="on main"):
                deploy.run(action, Path("."))

    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv(
        "STAGING_REFRESH_INSTANCE",
        "cerulean-338116:europe-west1:cerulean-cloud-test-database-instance-x",
    )
    with pytest.raises(ValueError, match="Unexpected STAGING"):
        deploy.run("promote", Path("."))


def test_cleanup_only_expires_abandoned_attempts():
    admin = Mock()
    admin.execute.return_value = [
        ("shared", "cerulean-branch-v1:retired:1"),
        ("ceru_test_1_1", None),
        ("ceru_test_2_1", "cerulean-branch-v1:protected:1"),
        (BRANCH, "cerulean-branch-v1:preparing:1"),
    ]
    deploy.maintain(admin, "shared")
    assert admin.execute.call_count == 2 and BRANCH in repr(admin.execute.call_args)


def test_publication_guards(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    for action in ("snapshot", "prepare"):
        with pytest.raises(SystemExit, match="privately"):
            deploy.run(action, tmp_path)
    path = tmp_path / "test.dump"
    path.write_bytes(b"data")
    approved = snapshot.checksum(path)
    bucket = Mock()
    blob = bucket.blob.return_value
    counts = dict(revision=BASE, orchestrator_run=1)
    with pytest.raises(ValueError, match="private bucket"):
        snapshot.publish(bucket, path, counts)
    bucket.iam_configuration.public_access_prevention = "enforced"

    old, previous, unrelated = Mock(), Mock(), Mock()
    unrelated.name = "manual.dump"
    for year, item in enumerate([old, previous, blob], 2020):
        item.name = f"{snapshot.PREFIX}/{year}0101T000000Z-abc.dump"
        item.time_created = datetime(year, 1, 1, tzinfo=timezone.utc)
    bucket.list_blobs.return_value = [old, previous, unrelated, blob]
    blob.upload_from_filename.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        snapshot.publish(bucket, path, counts)
    bucket.list_blobs.assert_not_called()
    blob.upload_from_filename.side_effect = None
    snapshot.publish(bucket, path, counts)
    assert f"TEST_SNAPSHOT_SHA256={approved}" in capsys.readouterr().out
    old.delete.assert_called_once_with(if_generation_match=old.generation)
    previous.delete.assert_not_called()
    unrelated.delete.assert_not_called()
    with pytest.raises(ValueError, match="Refresh"):
        snapshot.download(bucket, path, approved)
    blob.time_created = datetime.now(timezone.utc)
    blob.size = snapshot.MAX_ARCHIVE_BYTES + 1
    with pytest.raises(ValueError, match="size"):
        snapshot.download(bucket, path, approved)
    blob.size = 4
    newer = Mock(name="unapproved")
    newer.name = f"{snapshot.PREFIX}/20261201T000000Z-new.dump"
    newer.time_created = datetime.now(timezone.utc)
    newer.metadata = {"sha256": "f" * 64}
    bucket.list_blobs.return_value = [newer, blob]
    assert snapshot.download(bucket, path, approved) == counts
    newer.download_to_filename.assert_not_called()
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        snapshot.download(bucket, path, approved)
    blob.metadata["sha256"] = snapshot.checksum(path)
    with pytest.raises(ValueError, match="approve"):
        snapshot.download(bucket, path, approved)


@pytest.fixture
def console(monkeypatch):
    instance = "cerulean-cloud-staging-database-instance-123"
    target = f"{restore.PROJECT}:{restore.REGION}:{instance}"
    account = "recovery@cerulean-338116.iam.gserviceaccount.com"
    backup = "projects/cerulean-338116/backups/approved"
    principal = "operator@example.com"
    tag = "tagValues/42"
    for key, value in dict(
        STAGING_REFRESH_INSTANCE=target,
        STAGING_RESTORE_TAG=tag,
        RESTORE_ACCOUNT=account,
        GITHUB_RUN_ATTEMPT="1",
        GITHUB_REF="refs/heads/main",
        BACKUP=backup,
        RESTORE_PRINCIPAL=principal,
        RECOVERY_CONFIRMED="true",
        STAGING_REFRESH_TITILER_URL=STAGING_TILER,
        STAGING_REFRESH_TITILER_KEY="test",
        STAGING_REFRESH_PASSWORD="new-password",
    ).items():
        monkeypatch.setenv(key, value)
    now = "2026-12-14T12:00:00Z"
    clock = Mock()
    clock.time.return_value = restore.timestamp(now)
    monkeypatch.setattr(restore, "time", clock)
    end = dict(timestamp=now, operation=dict(id="op", last=True), protoPayload={})
    start = dict(
        timestamp=now,
        operation=dict(id="op", first=True),
        protoPayload={
            "authenticationInfo": {"principalEmail": principal},
            "request": {"body": {"backup": backup}},
        },
    )
    logs = [end, start, start]
    op = dict(
        targetProject=restore.PROJECT,
        targetId=instance,
        name="op",
        operationType="RESTORE_VOLUME",
        status="DONE",
        insertTime=now,
        endTime=now,
    )
    bindings = []
    permissions = "connect executeSql executeSqlReadOnly export clone".split()
    rule = dict(
        deniedPrincipals=["principalSet://goog/public:all"],
        exceptionPrincipals=[
            f"principal://iam.googleapis.com/projects/-/serviceAccounts/{account}"
        ],
        denialCondition=dict(
            expression="resource.matchTagId('tagKeys/1', 'tagValues/42')"
        ),
        deniedPermissions=[
            f"cloudsql.googleapis.com/instances.{p}" for p in permissions
        ],
    )
    settings = dict(
        tier="db-custom-32-49152",
        connectorEnforcement="REQUIRED",
        databaseFlags=[dict(name="cloudsql.iam_authentication", value="on")],
    )
    responses = {
        "iam policies get": {"rules": [{"denyRule": rule}]},
        "resource-manager tags values describe": {"parent": "tagKeys/1"},
        "sql instances describe": dict(
            connectionName=target,
            state="RUNNABLE",
            databaseVersion="POSTGRES_18",
            settings=settings,
        ),
        "sql operations list": [op],
        "sql operations describe": op,
    }

    def gcloud(command, *args):
        if command == "resource-manager tags bindings":
            if args[0] == "create":
                bindings.append({"tagValue": tag})
            if args[0] == "delete":
                bindings.pop()
            return bindings
        if command == "logging read":
            assert bindings and instance in args[0]
            return logs
        return responses[command]

    monkeypatch.setattr(restore, "gcloud", gcloud)
    return logs, responses


def test_restore_requires_isolation(console):
    _, responses = console
    responses["iam policies get"]["rules"][0]["denyRule"]["deniedPermissions"] = []
    with pytest.raises(restore.Blocked, match="access barrier"):
        restore.main("refresh")
    restore.main("guard")


@pytest.mark.parametrize(
    "fault",
    ["backup", "operator", "duplicate", "failed", "missing", "stale", "concurrent"],
)
def test_restore_stays_locked(console, monkeypatch, fault):
    logs, responses = console
    operations = responses["sql operations list"]
    if fault == "backup":
        logs[1]["protoPayload"]["request"]["body"]["backup"] += "-recovery"
    if fault == "operator":
        monkeypatch.setenv("RESTORE_PRINCIPAL", "another@example.com")
    if fault == "duplicate":
        logs[0]["operation"]["id"] = "other"
    if fault == "failed":
        operations[0]["error"] = {"errors": [{}]}
    if fault == "missing":
        logs.pop(0)
        restore.time.sleep.side_effect = lambda seconds: setattr(
            restore.time.time, "return_value", restore.time.time() + seconds
        )
        logs[0]["timestamp"] = "2026-12-14T13:05:00Z"
    if fault == "stale":
        operations[0]["insertTime"] = "2026-12-14T11:00:00Z"
    if fault == "concurrent":
        operations.append(dict(operations[0], name="other", status="RUNNING"))
    monkeypatch.setattr(restore, "sanitize", Mock(side_effect=AssertionError))
    with pytest.raises(restore.Blocked):
        restore.main("refresh")
    with pytest.raises(restore.Blocked, match="isolated"):
        restore.main("guard")


@pytest.mark.parametrize(
    "history, failure",
    [
        ("fresh", None),
        ("prod", None),
        ("prod", "rollback"),
        ("fresh", "tile"),
        ("prod", "second"),
    ],
    indirect=["history"],
)
def test_console_restore(
    console, history, failure, database, postgresql, tmp_path, monkeypatch
):
    archive = tmp_path / "staging.dump"
    postgresql.execute("""
        INSERT INTO accounts ("userId","providerId","accountId","accessToken")
            VALUES (11,'provider','staff','secret');
        UPDATE aoi_i18n SET status='draft' WHERE name='unlinked';
        UPDATE cls_i18n SET updated_by=9876;
        UPDATE slick SET active=true;
        ALTER TABLE slick DROP COLUMN unexpected_text;
    """)
    if failure == "rollback":
        postgresql.execute(
            "ALTER TABLE sentinel1_grd ADD CONSTRAINT late_failure CHECK (url='private')"
        )
    snapshot.dump(database, archive, "--exclude-table-data=public.spatial_ref_sys")
    tile = BytesIO()
    Image.linear_gradient("L").save(tile, format="PNG")
    response = httpx.Response(
        403 if failure == "tile" else 200,
        content=tile.getvalue(),
        request=httpx.Request("GET", STAGING_TILER),
    )

    def tile_request(*args, **kwargs):
        if failure == "second":
            console[1]["sql operations list"].append(
                dict(name="second", operationType="RESTORE_VOLUME", status="RUNNING")
            )
        return response

    monkeypatch.setattr(httpx, "get", tile_request)
    with snapshot.scratch_database() as admin:
        with psycopg.connect(**admin, autocommit=True) as conn:
            conn.execute(f"""
                CREATE ROLE cloudsqladmin LOGIN SUPERUSER;
                CREATE ROLE recovery LOGIN CREATEDB CREATEROLE;
                CREATE ROLE cerulean_snapshot_reader LOGIN;
                CREATE ROLE "{restore.SOURCE}" LOGIN PASSWORD 'copied';
                GRANT "{restore.SOURCE}", cerulean_snapshot_reader TO recovery WITH ADMIN OPTION
            """)
            conn.execute(
                f'CREATE DATABASE "{restore.SOURCE}" OWNER "{restore.SOURCE}" TEMPLATE postgres'
            )
            # Require real password authentication for both application names.
            hba = Path(conn.execute("SHOW hba_file").fetchone()[0])
            hba.write_text(
                f'local all "{restore.SOURCE}","{deploy.STAGING_LIVE}" scram-sha-256\n'
                + hba.read_text()
            )
            conn.execute("SELECT pg_reload_conf()")
        with psycopg.connect(**dict(admin, user="cloudsqladmin")) as conn:
            conn.execute("ALTER ROLE postgres RENAME TO original_admin")
            conn.execute("ALTER ROLE original_admin NOLOGIN")
            conn.execute(
                "CREATE ROLE postgres LOGIN; GRANT postgres TO recovery WITH ADMIN OPTION"
            )
        source = dict(
            admin, user=restore.SOURCE, dbname=restore.SOURCE, password="copied"
        )
        snapshot.restore(source, archive)
        db = dict(
            admin,
            user=deploy.STAGING_LIVE,
            dbname=deploy.STAGING_LIVE,
            password="new-password",
        )
        recovery = dict(admin, user="recovery")
        monkeypatch.setattr(
            deploy, "local", lambda port, *args: recovery if port == 5435 else db
        )
        with (
            psycopg.connect(**source) as conn,
            pytest.raises(psycopg.Error, match="STAGING"),
        ):
            conn.execute(restore.SQL)
        if failure:
            errors = {
                "rollback": psycopg.errors.CheckViolation,
                "tile": httpx.HTTPStatusError,
                "second": restore.Blocked,
            }
            with pytest.raises(errors[failure]):
                restore.main("refresh")
            with pytest.raises(restore.Blocked, match="isolated"):
                restore.main("guard")
        else:
            restore.main("refresh")
            restore.main("guard")
        with pytest.raises(
            psycopg.OperationalError, match="password authentication failed"
        ):
            psycopg.connect(**dict(db, password="copied"))
        if failure == "rollback":
            with pytest.raises(
                psycopg.OperationalError, match="password authentication failed"
            ):
                psycopg.connect(**db)
            db = dict(db, user="cloudsqladmin")
        with psycopg.connect(**db, autocommit=True) as conn:
            if failure == "rollback":
                assert conn.execute(
                    "SELECT to_regclass('staging_restore.receipt')"
                ).fetchone() == (None,)
                assert conn.execute("SELECT 1 FROM sessions").fetchone()
                assert conn.execute(
                    "SELECT 1 FROM tag WHERE short_name='exc'"
                ).fetchone()
                conn.execute(f'SET SESSION AUTHORIZATION "{deploy.STAGING_LIVE}"')
                conn.execute(restore.SQL)
                assert conn.execute("SELECT 1 FROM sessions").fetchone()
                conn.execute("ALTER TABLE slick ADD COLUMN unexpected_text text")
                with pytest.raises(psycopg.Error, match="Unexpected public schema"):
                    conn.execute(restore.SQL)
                conn.execute("ALTER TABLE slick DROP COLUMN unexpected_text")
                conn.execute(
                    "ALTER TABLE source_to_tag DISABLE TRIGGER source_to_tag_sync_exc_state_delete"
                )
                with pytest.raises(psycopg.Error, match="EXC"):
                    conn.execute(restore.SQL)
                return
            assert conn.execute(
                "SELECT operation FROM staging_restore.receipt"
            ).fetchall() == [("op",)]
            assert not conn.execute(
                "SELECT rolcanlogin FROM pg_roles WHERE rolname='cerulean_snapshot_reader'"
            ).fetchone()[0]
            check_copy(conn, postgresql)
            for query in (
                "SELECT * FROM trigger ORDER BY id",
                "SELECT id,source,active,hitl_verification,geometry FROM slick_to_source ORDER BY id",
                "SELECT id,geometry,cls,hitl_cls,active FROM slick ORDER BY id",
            ):
                assert (
                    conn.execute(query).fetchall()
                    == postgresql.execute(query).fetchall()
                )
            for query in (
                "SELECT FROM aoi WHERE name IN ('owned','private')",
                "SELECT FROM cls_i18n WHERE updated_by IS NOT NULL",
                "SELECT FROM layer WHERE source_url LIKE '%token%'",
            ):
                assert conn.execute(query).fetchone() is None, query
        assert snapshot.validate(db, full=True)["orchestrator_run"] == 1101
        snapshot.check_scene_urls(db, STAGING_TILER)
