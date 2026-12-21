"""Exercise the real PostGIS schema, dump, migration and cleanup on local databases."""

import shutil
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, Mock, call

import httpx
import psycopg
import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory

from scripts.schema_fixtures import aoi_fixture
from cerulean_cloud.db_route import DATABASE_COMMENT, check_test_route
from scripts.branch_db import cutover, deploy, restore, snapshot
from stack.branch_database import LIVE, NEXT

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
    monkeypatch.setattr(httpx, "get", aoi_fixture)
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
        INSERT INTO historical_run (trigger,cli_command,date_start,date_end,geometry,dry_run,
            queued_task_count,submission_start_time,git_hash,submission_success,submission_error)
            SELECT 1,'private','2020-01-01','2020-01-02',geometry,true,7,now(),'abc',false,'private' FROM slick;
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
            CREATE TABLE asa_backfill_receipt_20261120_pre2023 (
                id bigint PRIMARY KEY, vessel_set boolean NOT NULL, infra_set boolean NOT NULL, dark_set boolean NOT NULL);
            INSERT INTO asa_backfill_receipt_20261120_pre2023 VALUES (1,true,false,true);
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


def check_copy(db, original, *, staging=False):
    assert db.execute("SELECT id,email,role FROM users ORDER BY id").fetchall() == [
        (11, "reviewer@skytruth.org", "skytruth" if staging else "admin"),
        (12, "no-reviews@SkyTruth.org", "user" if staging else "admin"),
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
        assert counts["historical_run"] == 0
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
    deploy.isolate(admin, database, "123_1", "x" * 32, archive)
    admin.execute(f'ALTER DATABASE "{NEXT}" ALLOW_CONNECTIONS true')
    assert admin.execute("SELECT active,notes FROM slick WHERE id=1").fetchone() == (
        False,
        "private",
    )
    branch = dict(database, dbname=NEXT, user=deploy.BRANCH_ROLE, password="x" * 32)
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
    admin.execute(f'DROP DATABASE "{NEXT}"')


@pytest.mark.parametrize("history", ["prod"], indirect=True)
def test_stable_rollouts(database, postgresql, published_sample, monkeypatch):
    archive, _, blob = published_sample
    admin = postgresql
    login = dict(database, user=deploy.BRANCH_ROLE, password="x" * 32)
    ui = Mock()
    monkeypatch.setattr(cutover, "scale_ui", ui)
    stack = {"active_database": BRANCH, "titiler_sentinel_url": TILER}
    deploy.pulumi.side_effect = lambda *args: stack[args[-1]]

    def promote(route):
        monkeypatch.setenv("TEST_BRANCH_PASSWORD", login["password"])
        monkeypatch.setenv("TEST_DB_ROUTE", route)
        deploy.promote(admin, database, archive)

    def finish(route):
        stack.update(active_database=LIVE, test_db_route=route)
        cutover.finish(admin, route)
        assert set(cutover.inventory(admin)) == original_databases | {LIVE}

    def contents():
        with psycopg.connect(**dict(login, dbname=LIVE)) as db:
            comment = db.execute(DATABASE_COMMENT).fetchone()[0]
            return comment.split(":")[2], db.execute(
                "SELECT to_regclass('test_only')"
            ).fetchone()[0]

    original_databases = set(cutover.inventory(admin))
    admin.execute(f"CREATE DATABASE {BRANCH}")
    cutover.mark(admin, BRANCH, "cerulean-branch-v1:protected:1")
    with psycopg.connect(**dict(database, dbname=BRANCH)) as db:
        db.execute("""
            CREATE TABLE alembic_version(version_num text);
            INSERT INTO alembic_version VALUES ('feature');
            GRANT SELECT ON alembic_version TO cerulean_test_branch;
        """)
    with psycopg.connect(**dict(login, dbname=BRANCH), autocommit=True) as old:
        manifest = blob.metadata["counts"]
        blob.metadata["counts"] = '{"orchestrator_run": 1}'
        with pytest.raises(ValueError, match="manifest"):
            promote("124_1")
        ui.assert_not_called()
        assert NEXT not in cutover.inventory(admin)
        old.execute("SELECT 1")
        blob.metadata["counts"] = manifest
        promote("124_2")
        with pytest.raises(psycopg.OperationalError):
            old.execute("SELECT 1")
    assert contents() == ("124_2", None)
    assert BRANCH not in cutover.inventory(admin)
    finish("124_2")
    with psycopg.connect(**dict(login, dbname=LIVE), autocommit=True) as desktop:
        desktop.execute("CREATE TABLE test_only(id int)")
        promote("125_1")
        with pytest.raises(psycopg.OperationalError):
            desktop.execute("SELECT 1")
    assert contents() == ("125_1", None)
    # No health confirmation. A retry must work even when Pulumi still has the old route.
    cutover.cleanup(admin, LIVE)
    with pytest.raises(ValueError, match="Unexpected TEST"):
        cutover.finish(admin, "124_2")
    assert not cutover.inventory(admin)[cutover.RETIRED + "124_2"].online
    promote("125_2")
    finish("125_2")
    # Never terminate an unrelated login, even when it blocks the switch.
    ui.reset_mock()
    admin.execute("CREATE ROLE test_observer LOGIN")
    admin.execute(f'GRANT CONNECT ON DATABASE "{LIVE}" TO test_observer')
    with psycopg.connect(
        **dict(database, dbname=LIVE, user="test_observer")
    ) as observer:
        with pytest.raises(psycopg.errors.ObjectInUse):
            promote("126_1")
        observer.execute("SELECT 1")
    admin.execute(f'REVOKE CONNECT ON DATABASE "{LIVE}" FROM test_observer')
    admin.execute("DROP ROLE test_observer")
    assert ui.call_args_list == [call("0"), call("auto")]
    ui.reset_mock()
    # Force a failure after BOTH renames. The original names, flags and
    # deployment tags must survive, and the paused UI must come back.
    before = cutover.inventory(admin)
    with monkeypatch.context() as m:

        def fail_after_rename(conn, name, label):
            if name == LIVE:
                raise RuntimeError("late failure")
            deploy.mark(conn, name, label)

        m.setattr(cutover, "mark", fail_after_rename)
        with pytest.raises(RuntimeError, match="late failure"):
            promote("126_1")
    assert ui.call_args_list == [call("0"), call("auto")]
    assert cutover.inventory(admin) == before
    assert contents() == ("125_2", None)
    promote("127_1")
    finish("127_1")
    assert contents() == ("127_1", None)
    admin.execute(f'DROP DATABASE "{LIVE}"')


@pytest.mark.asyncio
async def test_route_requires_the_current_serving_database(monkeypatch):
    conn = AsyncMock()
    monkeypatch.delenv("TEST_DB_ROUTE", raising=False)
    await check_test_route(conn)
    conn.fetchval.assert_not_awaited()
    monkeypatch.setenv("TEST_DB_ROUTE", "123_1")
    for state in ("pending", "live"):
        conn.fetchval.return_value = f"cerulean-test-v2:{state}:123_1:feature"
        await check_test_route(conn)
    for comment in (
        None,
        "cerulean-test-v2:live:123_1:",
        "cerulean-test-v2:live:123_10:feature",
        "cerulean-test-v2:backup:123_1:feature",
        "cerulean-test-v2:restoring:123_1:feature",
        "cerulean-test-v2:ready:123_1:feature",
        "cerulean-test-v2:retired:123_1:feature",
    ):
        conn.fetchval.return_value = comment
        with pytest.raises(RuntimeError, match="Obsolete TEST"):
            await check_test_route(conn)


@pytest.mark.asyncio
async def test_old_backend_cannot_reconnect(database, postgresql, monkeypatch):
    from cerulean_cloud.cloud_function_historical_run import main as historical
    from cerulean_cloud.cloud_function_scene_relevancy import main as scene
    from cerulean_cloud.database_client import get_engine

    postgresql.autocommit = True
    cutover.mark(postgresql, database["dbname"], "cerulean-test-v2:live:10_1:feature")
    monkeypatch.setenv("TEST_DB_ROUTE", "10_1")
    engine = get_engine(
        "postgresql+asyncpg://{user}@{host}:{port}/{dbname}".format(**database)
    )
    async with engine.connect() as connection:
        assert (await connection.exec_driver_sql("SELECT 1")).scalar() == 1
    await engine.dispose()
    cutover.mark(postgresql, database["dbname"], "cerulean-test-v2:live:11_1:feature")
    with pytest.raises(RuntimeError, match="Obsolete TEST"):
        async with engine.connect():
            pytest.fail("old service acquired a new connection")
    await engine.dispose()
    for insert in (historical.add_trigger_row, scene.add_trigger_row):
        with pytest.raises(RuntimeError, match="Obsolete TEST"):
            await insert()
    with pytest.raises(RuntimeError, match="Obsolete TEST"):
        await historical.get_processed_scene_ids(["example"])


def test_target_guards(monkeypatch):
    for login, target in [
        (deploy.TEST_ADMIN, BRANCH),
        (deploy.STAGING_LIVE, BRANCH),
        (deploy.STAGING_LIVE, deploy.STAGING_LIVE),
    ]:
        with pytest.raises(ValueError, match="migration target"):
            deploy.upgrade(deploy.local(5434, login, "fixture", target), {})
    for stack, name in [
        ("prod20240903", NEXT),
        ("staging", NEXT),
        ("test", LIVE),
        ("test", BRANCH),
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


def test_cleanup_only_expires_abandoned_attempts(postgresql):
    admin = postgresql
    admin.autocommit = True
    for name in [BRANCH, NEXT, "ceru_test_2_1"]:
        admin.execute(f'CREATE DATABASE "{name}"')
    cutover.mark(admin, BRANCH, "cerulean-branch-v1:preparing:1")
    cutover.mark(admin, "ceru_test_2_1", "cerulean-branch-v1:protected:1")
    with pytest.raises(ValueError, match="marker"):
        cutover.discard_candidate(admin)
    cutover.mark(admin, NEXT, f"{cutover.MARKER}:preparing:1_1:1")
    cutover.discard_candidate(admin, expired_only=True)
    cutover.cleanup(admin, "ceru_test_2_1")
    databases = cutover.inventory(admin)
    assert BRANCH not in databases and NEXT not in databases
    assert "ceru_test_2_1" in databases
    admin.execute("DROP DATABASE ceru_test_2_1")


def test_cleanup_of_previous_workflow(postgresql):
    admin = postgresql
    admin.autocommit = True
    legacy = cutover.LEGACY_BACKUP
    admin.execute(f'CREATE DATABASE "{LIVE}"')
    admin.execute(f'CREATE DATABASE "{legacy}" ALLOW_CONNECTIONS false')
    cutover.mark(admin, LIVE, f"{cutover.MARKER}:pending:124_1:feature")
    cutover.mark(admin, legacy, f"{cutover.MARKER}:backup:123_1:feature")
    cutover.cleanup(admin, LIVE)
    assert legacy in cutover.inventory(admin)
    admin.execute(f'ALTER DATABASE "{legacy}" ALLOW_CONNECTIONS true')
    cutover.finish(admin, "124_1")
    assert legacy in cutover.inventory(admin)  # Never drop an online database.
    admin.execute(f'ALTER DATABASE "{legacy}" ALLOW_CONNECTIONS false')
    cutover.mark(admin, legacy, "unrelated")
    with pytest.raises(ValueError, match="marker"):
        cutover.cleanup(admin, LIVE)
    cutover.mark(admin, legacy, f"{cutover.MARKER}:backup:123_1:feature")
    cutover.cleanup(admin, LIVE)
    assert legacy not in cutover.inventory(admin)
    admin.execute(f'DROP DATABASE "{LIVE}"')


def test_publication_guards(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    with pytest.raises(SystemExit, match="privately"):
        deploy.run("snapshot", tmp_path)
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
    for key, value in dict(
        STAGING_REFRESH_INSTANCE=target,
        RESTORE_ACCOUNT=account,
        STAGING_REFRESH_TAG="tagValues/123",
        STAGING_RECOVERY_BUCKET="private-recovery",
        APPROVED_SCHEMA_SHA256="f" * 64,
        RESUME_OPERATION="",
        BACKUP=backup,
        RECOVERY_CONFIRMED="true",
        STAGING_REFRESH_TITILER_URL=STAGING_TILER,
        STAGING_REFRESH_PASSWORD="new-password",
    ).items():
        monkeypatch.setenv(key, value)
    now = "2026-12-14T12:00:00Z"
    clock = Mock()
    clock.time.return_value = datetime.fromisoformat(now).timestamp()

    def sleep(seconds):
        if seconds != 65 * 60:
            clock.time.return_value += 7201

    clock.sleep.side_effect = sleep
    monkeypatch.setattr(restore, "time", clock)
    end = dict(timestamp=now, operation=dict(id="op", last=True), protoPayload={})
    start = dict(
        timestamp=now,
        operation=dict(id="op", first=True),
        protoPayload={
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
    )
    responses = {
        "sql instances describe": dict(
            connectionName=target,
            state="RUNNABLE",
            settings=dict(
                tier="db-custom-4-15360",
                connectorEnforcement="REQUIRED",
            ),
        ),
        "resource-manager tags values describe": dict(
            parent="tagKeys/456", name="tagValues/123"
        ),
        "resource-manager tags bindings list": [],
        "iam policies get": dict(
            rules=[
                dict(
                    denyRule=restore.isolation_policy(
                        "tagKeys/456", "tagValues/123", account
                    )
                )
            ]
        ),
        "sql operations list": [op],
        "sql databases list": [{"name": restore.SOURCE}],
        "logging read": logs,
    }

    def gcloud(command, *args):
        bindings = responses["resource-manager tags bindings list"]
        if command in (
            "resource-manager tags bindings create",
            "resource-manager tags bindings delete",
        ):
            assert args == (
                f"--parent=//sqladmin.googleapis.com/projects/{restore.PROJECT}/instances/{instance}",
                "--location=europe-west1",
                "--tag-value=tagValues/123",
            )
            if command.endswith("create"):
                bindings.append(dict(tagValue="tagValues/123"))
            else:
                bindings.remove(dict(tagValue="tagValues/123"))
            return
        return responses[command]

    monkeypatch.setattr(restore, "gcloud", Mock(side_effect=gcloud))
    bucket = Mock()
    bucket.iam_configuration.public_access_prevention = "enforced"
    bucket.iam_configuration.uniform_bucket_level_access_enabled = True
    monkeypatch.setattr(
        snapshot.storage, "Client", lambda: Mock(get_bucket=Mock(return_value=bucket))
    )
    return responses


def test_restore_guard(console):
    with pytest.raises(restore.Blocked, match="unpublished"):
        restore.main("guard")
    console["sql databases list"] = [{"name": deploy.STAGING_LIVE}]
    restore.main("guard")
    console["sql operations list"][0]["status"] = "RUNNING"
    with pytest.raises(restore.Blocked, match="progress"):
        restore.main("guard")


def test_restore_guard_with_maintenance_tag(console):
    console["sql databases list"] = [{"name": deploy.STAGING_LIVE}]
    console["resource-manager tags bindings list"].append(
        dict(tagValue="tagValues/123")
    )
    with pytest.raises(restore.Blocked, match="isolated"):
        restore.main("guard")


@pytest.mark.parametrize(
    "fault",
    [
        "direct",
        "missing",
        "exception",
        "exemption",
        "condition",
        "no_connect",
        "resume",
    ],
)
def test_require_isolation_before_restore(console, monkeypatch, fault):
    rules = console["iam policies get"]["rules"]
    rule = rules[0]["denyRule"]
    if fault == "direct":
        console["sql instances describe"]["settings"]["connectorEnforcement"] = (
            "NOT_REQUIRED"
        )
    if fault == "missing":
        rules.clear()
    if fault == "exception":
        rule["exceptionPrincipals"].append("principal://goog/subject/other@example.com")
    if fault == "exemption":
        rule["exceptionPermissions"] = ["cloudsql.googleapis.com/instances.connect"]
    if fault == "condition":
        rule["denialCondition"]["expression"] = "false"
    if fault == "no_connect":
        rule["deniedPermissions"].remove("cloudsql.googleapis.com/instances.connect")
    if fault == "resume":
        monkeypatch.setenv("RESUME_OPERATION", "op")
    monkeypatch.setattr(restore, "wait_for_restore", Mock(side_effect=AssertionError))
    monkeypatch.setattr(restore, "repair_logins", Mock(side_effect=AssertionError))
    with pytest.raises(restore.Blocked, match="enforcement|isolation"):
        restore.main("refresh")
    assert not console["resource-manager tags bindings list"]


def test_isolate_before_console_and_keep_closed_on_import_failure(console, monkeypatch):
    bindings = console["resource-manager tags bindings list"]

    def wait(instance, backup):
        assert bindings == [dict(tagValue="tagValues/123")]
        restore.time.sleep.assert_called_once_with(65 * 60)
        return "op"

    monkeypatch.setattr(restore, "wait_for_restore", wait)
    monkeypatch.setattr(
        restore, "repair_logins", Mock(side_effect=RuntimeError("import failed"))
    )
    with pytest.raises(RuntimeError, match="import failed"):
        restore.main("refresh")
    assert bindings == [dict(tagValue="tagValues/123")]


@pytest.mark.parametrize("fault", ["early_restore", "tag_removed", "policy_changed"])
def test_recheck_after_certificate_expiry(console, monkeypatch, fault):
    def during_wait(seconds):
        assert seconds == 65 * 60
        if fault == "early_restore":
            ops = console["sql operations list"]
            console["sql operations list"] = [*ops, dict(ops[0], name="early")]
        elif fault == "tag_removed":
            console["resource-manager tags bindings list"].clear()
        else:
            console["iam policies get"]["rules"].clear()

    restore.time.sleep.side_effect = during_wait
    monkeypatch.setattr(restore, "wait_for_restore", Mock(side_effect=AssertionError))
    with pytest.raises(restore.Blocked, match="isolation"):
        restore.main("refresh")
    assert not any(
        args[0] == "resource-manager tags bindings delete"
        for args, _ in restore.gcloud.call_args_list
    )


def test_recovery_upload(console):
    bucket = restore.recovery_bucket()
    bucket.name = "private-recovery"
    iam = bucket.iam_configuration
    iam.public_access_prevention = "inherited"
    with pytest.raises(restore.Blocked, match="private"):
        restore.repair_logins("instance", "repair")
    bucket.blob.assert_not_called()
    iam.public_access_prevention = "enforced"
    blob = bucket.blob.return_value
    blob.name = "recovery-abc.sql"
    blob.generation = 12
    restore.gcloud.side_effect = RuntimeError("import failed")
    with pytest.raises(RuntimeError, match="import failed"):
        restore.repair_logins("instance", "repair")
    blob.upload_from_string.assert_called_once_with("repair", if_generation_match=0)
    restore.gcloud.assert_called_once_with(
        "sql import sql",
        "instance",
        "gs://private-recovery/recovery-abc.sql",
        "--database=postgres",
        "--user=postgres",
    )
    blob.delete.assert_called_once_with(if_generation_match=12)


@pytest.mark.parametrize(
    "fault",
    [
        "backup",
        "unconfirmed",
        "target",
        "conflict",
        "failed",
        "missing",
        "stale",
        "concurrent",
    ],
)
def test_restore_refuses_before_connecting(console, monkeypatch, fault):
    logs = console["logging read"]
    operations = console["sql operations list"]
    if fault == "backup":
        logs[1]["protoPayload"]["request"]["body"]["backup"] += "-recovery"
    if fault == "unconfirmed":
        monkeypatch.setenv("RECOVERY_CONFIRMED", "false")
    if fault == "target":
        operations[0]["targetId"] = "other"
    if fault == "conflict":
        logs[0]["operation"]["id"] = "other"
    if fault == "failed":
        operations[0]["error"] = {"errors": [{}]}
    if fault == "missing":
        logs.pop(0)
    if fault == "stale":
        operations[0]["insertTime"] = "2026-12-14T11:00:00Z"
    if fault == "concurrent":
        operations.append(dict(operations[0], name="other", status="RUNNING"))
    monkeypatch.setattr(psycopg, "connect", Mock(side_effect=AssertionError))
    monkeypatch.setattr(restore, "repair_logins", Mock(side_effect=AssertionError))
    with pytest.raises(restore.Blocked):
        restore.main("refresh")


@pytest.mark.parametrize(
    "history, failure",
    [
        ("fresh", None),
        ("prod", None),
        ("prod", "rollback"),
        ("fresh", "resume"),
        ("fresh", "second"),
        ("fresh", "published_login"),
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
        UPDATE users SET "firstName"='private', location='private' WHERE id=11;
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
    monkeypatch.setattr(httpx, "get", Mock(side_effect=AssertionError))
    with snapshot.scratch_database() as admin:
        with psycopg.connect(**admin, autocommit=True) as conn:
            conn.execute(f"""
                CREATE ROLE cloudsqladmin LOGIN SUPERUSER;
                CREATE ROLE cloudsqlsuperuser LOGIN PASSWORD 'managed';
                CREATE ROLE cerulean_snapshot_reader LOGIN PASSWORD 'copied';
                CREATE ROLE "{restore.SOURCE}" LOGIN CREATEDB PASSWORD 'copied';
            """)
            if failure == "resume":
                conn.execute("""
                    CREATE ROLE cc_ro_ethan LOGIN PASSWORD 'copied';
                    CREATE ROLE cc_ro_skytruth LOGIN PASSWORD 'copied';
                """)
            conn.execute(
                f'CREATE DATABASE "{restore.SOURCE}" OWNER "{restore.SOURCE}" TEMPLATE postgres'
            )
            conn.execute("CREATE DATABASE unrelated")
            # Require real password authentication for both application names.
            hba = Path(conn.execute("SHOW hba_file").fetchone()[0])
            hba.write_text(
                f'local all "{restore.SOURCE}","{deploy.STAGING_LIVE}" scram-sha-256\n'
                + hba.read_text()
            )
            conn.execute("SELECT pg_reload_conf()")

        # Execute exactly the SQL Cloud SQL imports. The restored server has no
        # recovery login. Only the control plane can import as postgres.
        def import_logins(instance, statement):
            assert restore.isolated(instance)
            assert "SCRAM-SHA-256$" in statement and "new-password" not in statement
            with psycopg.connect(**admin) as conn:
                conn.execute(statement)

        monkeypatch.setattr(restore, "repair_logins", import_logins)
        source = dict(
            admin, user=restore.SOURCE, dbname=restore.SOURCE, password="copied"
        )
        snapshot.restore(source, archive)

        # Use the same public-schema review process as the workflow.
        def approve_schema(db):
            schema = tmp_path / "approved.dump"
            snapshot.dump(db, schema, "--schema-only")
            monkeypatch.setenv(
                "APPROVED_SCHEMA_SHA256", snapshot.ddl_digest(schema, skip_indexes=True)
            )

        approve_schema(source)
        with psycopg.connect(**source) as conn:
            conn.execute("CREATE INDEX harmless_idx ON slick(notes)")
        monkeypatch.setattr(
            deploy,
            "local",
            lambda port, user, password, dbname="postgres": dict(
                admin,
                user=user,
                password=password,
                dbname=dbname,
            ),
        )
        # Live PROD has no STAGING login, so the sanitizer cannot apply there.
        with (
            psycopg.connect(**source) as conn,
            pytest.raises(psycopg.Error, match="quarantined"),
        ):
            conn.execute(restore.SQL)
        db = dict(
            admin,
            user=deploy.STAGING_LIVE,
            dbname=deploy.STAGING_LIVE,
            password="new-password",
        )
        copy = dict(admin, user="cloudsqladmin", dbname=restore.SOURCE)
        if failure == "published_login":
            connect = psycopg.connect

            def unreachable(**kwargs):
                if kwargs["dbname"] == deploy.STAGING_LIVE:
                    raise psycopg.OperationalError("cannot verify published login")
                return connect(**kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(psycopg, "connect", unreachable)
                with pytest.raises(psycopg.OperationalError, match="published login"):
                    restore.main("refresh")
            assert console["resource-manager tags bindings list"]
            with connect(**db) as conn:
                assert conn.execute("SELECT count(*) FROM sessions").fetchone() == (0,)
            return
        if failure == "resume":
            console["resource-manager tags bindings list"].append(
                dict(tagValue="tagValues/123")
            )
            with monkeypatch.context() as patch:
                patch.setenv("RESUME_OPERATION", "op")
                with pytest.raises(
                    psycopg.errors.RaiseException, match="original refresh"
                ):
                    restore.main("refresh")
            with psycopg.connect(**copy, autocommit=True) as conn:
                conn.execute(f'CREATE DATABASE "{deploy.STAGING_LIVE}"')
                with pytest.raises(psycopg.errors.RaiseException, match="unambiguous"):
                    restore.main("refresh")
                conn.execute(f'DROP DATABASE "{deploy.STAGING_LIVE}"')
                for unknown in ("cc_ro_other", "cloudsqlother"):
                    conn.execute(f"CREATE ROLE {unknown} LOGIN")
                    with pytest.raises(
                        psycopg.errors.RaiseException,
                        match="Unexpected restored logins",
                    ):
                        restore.main("refresh")
                    conn.execute(f"DROP ROLE {unknown}")
                assert conn.execute("""
                    SELECT count(*) FROM pg_authid WHERE rolcanlogin AND rolpassword IS NOT NULL
                    AND rolname IN ('cc_ro_ethan','cc_ro_skytruth')
                """).fetchone() == (2,)

        if failure in ("resume", "second"):
            verify = snapshot.check_scene_urls

            def interrupt(*args):
                verify(*args)
                if failure == "resume":
                    raise SystemExit
                ops = console["sql operations list"]
                ops.append(dict(ops[0], name="second", status="RUNNING"))

            with monkeypatch.context() as patch:
                patch.setattr(snapshot, "check_scene_urls", interrupt)
                with pytest.raises(
                    SystemExit if failure == "resume" else restore.Blocked
                ):
                    restore.main("refresh")
            assert console["resource-manager tags bindings list"]
            if failure == "second":
                with pytest.raises(restore.Blocked, match="progress"):
                    restore.main("guard")
                return
        if failure == "rollback":
            with pytest.raises(psycopg.errors.CheckViolation):
                restore.main("refresh")
        if failure:
            assert console["resource-manager tags bindings list"]
            for login in (db, dict(db, dbname=restore.SOURCE), source):
                with pytest.raises(psycopg.OperationalError):
                    psycopg.connect(**login)
            monkeypatch.setenv("RESUME_OPERATION", "op")
            if failure == "rollback":
                with psycopg.connect(**copy, autocommit=True) as conn:
                    conn.execute(
                        "ALTER TABLE sentinel1_grd DROP CONSTRAINT late_failure"
                    )
                    conn.execute(f'SET SESSION AUTHORIZATION "{deploy.STAGING_LIVE}"')
                    conn.execute(restore.SQL)
                    assert conn.execute("SELECT 1 FROM sessions").fetchone()
                    conn.execute(
                        "ALTER TABLE source_to_tag DISABLE TRIGGER source_to_tag_sync_exc_state_delete"
                    )
                    with pytest.raises(psycopg.Error, match="EXC"):
                        conn.execute(restore.SQL)
                    conn.execute(
                        "ALTER TABLE source_to_tag ENABLE TRIGGER source_to_tag_sync_exc_state_delete"
                    )
                approve_schema(copy)
                with psycopg.connect(**copy) as conn:
                    conn.execute("ALTER TABLE slick ADD COLUMN unexpected_text text")
                with pytest.raises(restore.Blocked, match="Unexpected public schema"):
                    restore.main("refresh")
                with psycopg.connect(**copy) as conn:
                    conn.execute("ALTER TABLE slick DROP COLUMN unexpected_text")
            else:
                with psycopg.connect(**copy) as conn:
                    assert conn.execute("""
                        SELECT rolname, rolcanlogin, rolpassword IS NOT NULL FROM pg_authid
                        WHERE rolname IN ('cc_ro_ethan','cc_ro_skytruth',
                                          'cerulean_snapshot_reader','cloudsqlsuperuser')
                        ORDER BY rolname
                    """).fetchall() == [
                        ("cc_ro_ethan", False, False),
                        ("cc_ro_skytruth", False, False),
                        ("cerulean_snapshot_reader", False, False),
                        ("cloudsqlsuperuser", True, True),
                    ]
                    assert conn.execute(
                        "SELECT operation FROM staging_restore.receipt"
                    ).fetchall() == [("op",)]
                with monkeypatch.context() as patch:
                    patch.setenv("BACKUP", "projects/cerulean-338116/backups/different")
                    with pytest.raises(
                        psycopg.errors.RaiseException, match="original refresh"
                    ):
                        restore.main("refresh")
        restore.main("refresh")
        assert not console["resource-manager tags bindings list"]
        with pytest.raises(psycopg.OperationalError, match="authentication failed"):
            psycopg.connect(**dict(db, password="copied"))
        with psycopg.connect(**db, autocommit=True) as conn:
            assert conn.execute(
                "SELECT rolcanlogin FROM pg_roles WHERE rolname='cerulean_snapshot_reader'"
            ).fetchone() == (False,)
            assert (
                conn.execute(
                    "SELECT FROM pg_database WHERE datname='unrelated'"
                ).fetchone()
                is not None
            )
            check_copy(conn, postgresql, staging=True)
            assert conn.execute(
                "SELECT cli_command,geometry,submission_error FROM historical_run"
            ).fetchall() == [("redacted", None, None)]
            for query in (
                "SELECT * FROM trigger ORDER BY id",
                "SELECT id,trigger,date_start,date_end,dry_run,queued_task_count,submission_start_time,git_hash,submission_success FROM historical_run",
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
