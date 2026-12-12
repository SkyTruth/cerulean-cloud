"""Exercise the snapshot with real Cerulean DDL, PostGIS and pg_dump/restore."""

from contextlib import closing
from pathlib import Path
import shutil

import httpx
import psycopg2
import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory

from scripts.branch_db import snapshot, deploy, sample, staging


class GeoJSON:
    def json(self):
        return {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {
                        "GEONAME": "Test EEZ",
                        "MRGID": 123,
                        "SOVEREIGN1": "Testland",
                        "SOVEREIGN2": None,
                        "NAME": "Test",
                        "WDPAID": 123,
                        "DESIG": "test",
                        "DESIG_TYPE": "test",
                        "STATUS_YR": 2020,
                        "MANG_AUTH": "test",
                        "PARENT_ISO": "TST",
                    },
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[-1, -1], [-1, 1], [1, 1], [1, -1], [-1, -1]]],
                    },
                }
            ],
        }


@pytest.fixture
def baseline(postgresql, monkeypatch):
    info = postgresql.info
    db = dict(host=info.host, port=info.port, user=info.user, dbname=info.dbname)
    monkeypatch.setenv(
        "DB_URL", f"postgresql://{info.user}@{info.host}:{info.port}/{info.dbname}"
    )
    monkeypatch.setattr(httpx, "get", lambda *args, **kwargs: GeoJSON())
    command.upgrade(Config("alembic.ini"), "9c73b5c1d2e4")
    with postgresql.cursor() as cur:
        cur.execute("""
            INSERT INTO users (id, email) VALUES (9876,'pii@example.com');
            INSERT INTO sessions ("userId", "expiresAt", token) VALUES (9876,now(),'secret');
            INSERT INTO trigger (trigger_logs,trigger_type) VALUES ('private','private');
            INSERT INTO sentinel1_grd (scene_id,start_time,end_time,url,geometry)
                VALUES ('scene',now(),now(),'private','POLYGON((0 0,1 0,1 1,0 0))');
            INSERT INTO orchestrator_run (inference_start_time,inference_end_time,inference_run_logs,geometry,trigger,model,sentinel1_grd)
                SELECT now(),now(),'private',geometry,1,1,id FROM sentinel1_grd;
            INSERT INTO slick (slick_timestamp,geometry,active,orchestrator_run,inference_idx,cls,notes)
                VALUES (now(),'MULTIPOLYGON(((0 0,1 0,1 1,0 0)))',false,1,1,1,'private');
            INSERT INTO hitl_request (slick,"user",escalation) VALUES (1,9876,'private');
            INSERT INTO hitl_slick (slick,"user",cls,is_duplicate) VALUES (1,9876,1,true);
            INSERT INTO source (id,type,ext_id) VALUES (808,1,'private');
            INSERT INTO source_vessel (source_id,ext_name) VALUES (808,'private');
            INSERT INTO slick_to_source (slick,source,active,geometry,geojson_fc,hitl_user,hitl_notes)
                VALUES (1,808,true,'POINT(0 0)','{"private":true}',9876,'private');
            INSERT INTO source_to_tag (source_ext_id,source_type,tag)
                SELECT 'private',1,id FROM tag;
            INSERT INTO aoi (type,name,geometry)
                SELECT id,'private','MULTIPOLYGON(((0 0,1 0,1 1,0 0)))' FROM aoi_type WHERE short_name='USER';
            WITH unrelated AS (
                INSERT INTO aoi (type,name,geometry)
                  SELECT id,'unrelated','MULTIPOLYGON(((5 5,6 5,6 6,5 5)))'
                  FROM aoi_type WHERE short_name='EEZ' RETURNING id
            ) INSERT INTO aoi_chunks (id,geometry)
              SELECT id,'SRID=4326;POLYGON((5 5,6 5,6 6,5 5))' FROM unrelated;
            ALTER TABLE slick ADD COLUMN unexpected_text text;
            UPDATE slick SET unexpected_text='private';
        """)
    postgresql.commit()
    return db


def test_snapshot_round_trip(baseline, tmp_path, monkeypatch):
    archive = tmp_path / "snapshot.dump"
    scratch = dict(baseline, dbname="snapshot_build")
    reader = dict(baseline, user="cerulean_snapshot_reader")
    name = "ceru_test_100_2"
    with closing(psycopg2.connect(**baseline)) as admin:
        admin.autocommit = True
        with admin.cursor() as cur:
            cur.execute("CREATE DATABASE snapshot_build")
            cur.execute("CREATE ROLE cerulean_snapshot_reader LOGIN")
            cur.execute(Path("scripts/branch_db/reader.sql").read_text())
            cur.execute("CREATE ROLE cerulean_test_branch LOGIN")
            branch = deploy.provision(cur, baseline, name, "x" * 32)
            branch["host"] = "127.0.0.1"
        with closing(psycopg2.connect(**scratch)) as conn, conn, conn.cursor() as cur:
            cur.execute("CREATE EXTENSION postgis")
        with pytest.raises(ValueError, match="Review public DDL"):
            snapshot.build(reader, scratch, archive, None)
        assert not archive.exists()
        approved = snapshot.ddl_digest(archive.with_suffix(".schema"))
        counts = snapshot.build(reader, scratch, archive, approved)
        assert counts["revision"] == "9c73b5c1d2e4"
        assert counts["aoi"] == counts["aoi_chunks"] == 3
        snapshot.restore(branch, archive)
        snapshot.analyze(branch)
        assert snapshot.validate(branch) == counts
        with closing(psycopg2.connect(**branch)) as conn, conn.cursor() as cur:
            cur.execute("""
              SELECT u.email, h."user", a.hitl_user, s.unexpected_text,
                     (SELECT count(*) FROM source_to_tag),
                     (SELECT count(*) FROM tag),
                     (SELECT count(*) FROM slick_to_aoi),
                     (SELECT count(*) FROM pg_trigger WHERE tgname='slick_before_trigger')
              FROM hitl_request h JOIN users u ON h."user"=u.id
              JOIN slick s ON s.id=h.slick JOIN slick_to_source a ON a.slick=s.id
            """)
            assert cur.fetchone() == (
                "reviewer-1@example.invalid",
                1,
                1,
                None,
                2,
                2,
                3,
                1,
            )
            cur.execute("""
                SELECT s.id, s.ext_id, v.ext_name, a.geojson_fc, tr.trigger_logs, r.inference_run_logs,
                       (SELECT count(*) FROM aoi WHERE name='private')
                FROM source s JOIN source_vessel v ON v.source_id=s.id
                JOIN slick_to_source a ON a.source=s.id JOIN slick k ON k.id=a.slick
                JOIN orchestrator_run r ON r.id=k.orchestrator_run
                JOIN trigger tr ON tr.id=r.trigger
            """)
            assert cur.fetchone() == (
                1,
                "sample-1",
                None,
                {"type": "FeatureCollection", "features": []},
                "redacted",
                "redacted",
                0,
            )
            cur.execute(
                "INSERT INTO users (email) VALUES ('new@example.invalid') RETURNING id"
            )
            assert cur.fetchone() == (2,)
        # Add an actual branch-only migration outside the checkout. Its assertion
        # would fail on a newly seeded database with no historical slicks.
        # Keep this demonstration independent of new branch revisions.
        feature_migration(tmp_path, monkeypatch)
        with pytest.raises(ValueError, match="manifest"):
            deploy.migrate(branch, dict(counts, slick=10))
        # An unknown baseline fails before Alembic can write anything.
        with closing(psycopg2.connect(**branch)) as conn, conn, conn.cursor() as cur:
            cur.execute("UPDATE alembic_version SET version_num='unrelated'")
        with pytest.raises(ValueError, match="snapshot revision"):
            deploy.migrate(branch, dict(counts, revision="unrelated"))
        with closing(psycopg2.connect(**branch)) as conn, conn, conn.cursor() as cur:
            assert snapshot.revision(cur) == "unrelated"
            cur.execute(
                "UPDATE alembic_version SET version_num=%s", (counts["revision"],)
            )
        deploy.migrate(branch, counts)
        with closing(psycopg2.connect(**branch)) as conn, conn.cursor() as cur:
            assert snapshot.revision(cur) == "test_feature"
            cur.execute("SELECT active FROM slick")
            assert cur.fetchone() == (True,)
        with admin.cursor() as cur:
            cur.execute("SELECT active FROM slick")
            assert cur.fetchone() == (False,)
            deploy.mark(cur, name, "protected")
            monkeypatch.setattr(deploy.time, "time", lambda: 10**10)
            deploy.maintain(cur, "shared")
            deploy.maintain(cur, name, retire=True)
            cur.execute(
                "SELECT shobj_description(oid,'pg_database') FROM pg_database WHERE datname=%s",
                (name,),
            )
            assert "protected" in cur.fetchone()[0]
            with closing(psycopg2.connect(**branch)) as active:
                deploy.maintain(cur, "shared", retire=True)
                assert not active.closed
            # Even a retired marker cannot override the stack output.
            deploy.maintain(cur, name)
            cur.execute("SELECT FROM pg_database WHERE datname=%s", (name,))
            assert cur.fetchone() is not None
            deploy.maintain(cur, "shared")
            cur.execute("SELECT FROM pg_database WHERE datname=%s", (name,))
            assert not cur.fetchall()
            cur.execute("DROP DATABASE snapshot_build")


@pytest.mark.parametrize(
    "stack,name",
    [
        ("prod20240903", "ceru_test_150_1"),
        ("staging", "ceru_test_150_1"),
        ("test", "cerulean-cloud-test-database"),
        ("test", "ceru_test_150_1; DROP TABLE public.slick"),
        ("test", "ceru_test_150_0"),
    ],
)
def test_branch_target_rejects_other_destinations(stack, name):
    with pytest.raises(ValueError):
        deploy.check_target(stack, name, "x" * 32)


def test_select_database(monkeypatch):
    from scripts.branch_db import select_database

    def changes(existing, all_files):
        def output(args, text):
            assert args[0] == "git"
            if args[1] == "rev-parse":
                return "main-sha"
            assert "main-sha" in args and "HEAD" in args
            return existing if "--diff-filter=a" in args else all_files

        monkeypatch.setattr(select_database.subprocess, "check_output", output)

    changes("", "")
    assert not select_database.isolation_required()
    assert select_database.isolation_required(force=True)
    changes("", "alembic/versions/new.py")
    assert select_database.isolation_required()
    changes("alembic/versions/edited.py", "alembic/versions/edited.py")
    with pytest.raises(ValueError, match="add a new revision"):
        select_database.isolation_required()


def test_manifest_rejects_corrupt_and_stale_data(tmp_path, monkeypatch):
    import json
    from datetime import datetime, timezone, timedelta
    from unittest.mock import Mock

    bucket = Mock()
    monkeypatch.setattr(snapshot, "bucket", lambda: bucket)
    now = datetime.now(timezone.utc)
    archive = tmp_path / "bad.dump"
    archive.write_bytes(b"invalid")
    bucket.get_blob.return_value.size = len(b"invalid")
    for age, error in [(15, "Refresh"), (1, "checksum")]:
        bucket.blob.return_value.download_as_bytes.return_value = json.dumps(
            {
                "created": (now - timedelta(days=age)).isoformat(),
                "key": "cerulean/v1/20261211T120000Z-abcdef123.dump",
                "sha256": "0" * 64,
                "counts": {"orchestrator_run": 1},
            }
        ).encode()
        with pytest.raises(ValueError, match=error):
            snapshot.download(archive)


def test_blank_database_to_branch_head(postgresql, monkeypatch):
    """The actual branch must also install using only migration-provided seed data."""
    info = postgresql.info
    monkeypatch.setenv(
        "DB_URL", f"postgresql://{info.user}@{info.host}:{info.port}/{info.dbname}"
    )
    monkeypatch.setattr(httpx, "get", lambda *args, **kwargs: GeoJSON())
    command.upgrade(Config("alembic.ini"), "head")
    with postgresql.cursor() as cur:
        assert snapshot.revision(cur) == ScriptDirectory("alembic").get_current_head()


def test_publisher_only_updates_pointer_after_private_upload(tmp_path, monkeypatch):
    import json
    from unittest.mock import Mock

    bucket = Mock()
    monkeypatch.setattr(snapshot, "bucket", lambda: bucket)
    bucket.get_blob.return_value = None
    bucket.list_blobs.return_value = []
    bucket.iam_configuration.public_access_prevention = "inherited"
    archive = tmp_path / "fixture.dump"
    archive.write_bytes(b"fixture")
    counts = {"revision": "abc123", "orchestrator_run": 1000}
    with pytest.raises(ValueError, match="public access prevention"):
        snapshot.publish(archive, counts)
    bucket.blob.assert_not_called()
    bucket.iam_configuration.public_access_prevention = "enforced"
    bucket.iam_configuration.uniform_bucket_level_access_enabled = True
    blob = bucket.blob.return_value
    blob.upload_from_filename.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        snapshot.publish(archive, counts)
    blob.upload_from_string.assert_not_called()
    blob.upload_from_filename.side_effect = None
    snapshot.publish(archive, counts)
    assert blob.upload_from_filename.call_args.kwargs["if_generation_match"] == 0
    manifest = blob.upload_from_string.call_args.args[0]
    assert json.loads(manifest)["counts"] == counts
    blob.download_as_bytes.return_value = manifest.encode()
    bucket.get_blob.return_value = blob
    blob.generation = 4
    blob.size = archive.stat().st_size
    assert snapshot.download(archive) == counts
    previous = json.loads(manifest)["key"]
    blob.size = snapshot.MAX_ARCHIVE_BYTES + 1
    with pytest.raises(ValueError, match="oversized"):
        snapshot.download(archive)
    assert blob.download_to_filename.call_count == 1
    old, backup, unrelated = Mock(), Mock(), Mock()
    old.name = "cerulean/v1/20200101T000000Z-abc.dump"
    backup.name = previous
    unrelated.name = "cerulean/v1/manual.dump"
    bucket.list_blobs.return_value = [old, backup, unrelated]
    snapshot.publish(archive, {"revision": "next"})
    assert json.loads(blob.upload_from_string.call_args.args[0])["previous"] == previous
    assert blob.upload_from_string.call_args.kwargs["if_generation_match"] == 4
    old.delete.assert_called_once_with(if_generation_match=old.generation)
    backup.delete.assert_not_called()
    unrelated.delete.assert_not_called()
    monkeypatch.setattr(snapshot, "MAX_ARCHIVE_BYTES", 1)
    with pytest.raises(ValueError, match="size budget"):
        snapshot.publish(archive, counts)


def test_expiry_filters_and_failed_preparation():
    from unittest.mock import Mock

    cur = Mock()
    cur.fetchall.return_value = [
        ("cerulean-cloud-test-database", "cerulean-branch-v1:retired:1"),
        ("ceru_test_101_1", None),
        ("ceru_test_102_1", "cerulean-branch-v1:protected:1"),
        ("ceru_test_103_1", "cerulean-branch-v1:retired:1"),
        ("ceru_test_104_1", "cerulean-branch-v1:preparing:1"),
    ]
    deploy.maintain(cur, "ceru_test_103_1")
    assert cur.execute.call_count == 2
    assert "ceru_test_104_1" in repr(cur.execute.call_args)


def add_history(cur):
    cur.execute("""
        INSERT INTO orchestrator_run
          (inference_start_time,inference_end_time,inference_run_logs,geometry,trigger,model,sentinel1_grd)
          SELECT now(),now(),'private',geometry,1,1,id
          FROM sentinel1_grd CROSS JOIN generate_series(1,1100);
        INSERT INTO source (id,type,ext_id) VALUES (809,1,'unassociated');
        INSERT INTO source_vessel (source_id,ext_name) VALUES (809,'secret');
    """)


def test_run_budget_and_empty_aois(baseline, tmp_path):
    scratch = dict(baseline, dbname="empty_aois")
    with closing(psycopg2.connect(**baseline)) as conn, conn.cursor() as cur:
        conn.autocommit = True
        add_history(cur)
        cur.execute(sample.RUNS, {"limit": sample.RUN_LIMIT})
        ids = [row[0] for row in cur]
        assert len(ids) == len(set(ids)) == 1000
        assert {1, 1101} <= set(ids)
        cur.execute("TRUNCATE aoi CASCADE")
        cur.execute("""
            INSERT INTO slick (slick_timestamp,geometry,active,orchestrator_run,inference_idx,cls)
            SELECT now(),'MULTIPOLYGON(((0 0,1 0,1 1,0 0)))',true,r.id,n,1
            FROM orchestrator_run r CROSS JOIN generate_series(2,3) n
        """)
        cur.execute("CREATE DATABASE empty_aois")
        with (
            closing(psycopg2.connect(**scratch)) as target,
            target,
            target.cursor() as dst,
        ):
            dst.execute("CREATE EXTENSION postgis")
        archive = tmp_path / "sample.dump"
        schema = archive.with_suffix(".schema")
        snapshot.dump(baseline, schema, "--schema-only")
        counts = snapshot.build(baseline, scratch, archive, snapshot.ddl_digest(schema))
        assert counts["orchestrator_run"] == 1000
        assert counts["aoi"] == counts["aoi_chunks"] == counts["slick_to_aoi"] == 0
        assert counts["source"] == 1
        assert counts["slick"] == 2001
        cur.execute("DROP DATABASE empty_aois")


def feature_migration(tmp_path, monkeypatch):
    (tmp_path / "alembic/versions").mkdir(parents=True)
    for rev in ScriptDirectory("alembic").iterate_revisions("9c73b5c1d2e4", "base"):
        shutil.copy(rev.path, tmp_path / "alembic/versions")
    shutil.copy("alembic/env.py", tmp_path / "alembic")
    shutil.copy("alembic.ini", tmp_path)
    (tmp_path / "alembic/versions/feature.py").write_text("""
from alembic import op
revision = 'test_feature'
down_revision = '9c73b5c1d2e4'
def upgrade():
    assert op.get_bind().exec_driver_sql("UPDATE slick SET active=true").rowcount == 1
""")
    monkeypatch.chdir(tmp_path)


def test_staging_refresh_and_guarded_promotion(baseline, tmp_path, monkeypatch):
    admin = dict(baseline, dbname="postgres", password="local")
    live = dict(admin, dbname=staging.LIVE)
    candidate = dict(admin, dbname=staging.CANDIDATE)
    with closing(psycopg2.connect(**baseline)) as conn, conn.cursor() as cur:
        conn.autocommit = True
        add_history(cur)
        cur.execute('CREATE DATABASE "cerulean-cloud-staging-database"')
        with closing(psycopg2.connect(**live)) as db, db, db.cursor() as current:
            current.execute("""
                CREATE TABLE alembic_version (version_num text);
                INSERT INTO alembic_version VALUES ('wrong_head');
                CREATE TABLE old_private_data (id int);
            """)
        schema = tmp_path / "full.schema"
        snapshot.dump(baseline, schema, "--schema-only")
        approved = snapshot.ddl_digest(schema)
        with pytest.raises(ValueError, match="Review public DDL"):
            staging.prepare(admin, baseline, "unapproved")
        assert staging.inspect_database(cur, staging.CANDIDATE) is None
        staging.prepare(admin, baseline, approved)
        counts = snapshot.validate(candidate)
        assert counts["orchestrator_run"] == 1101
        assert counts["source"] == 2
        assert counts["aoi"] == counts["aoi_chunks"] == 4
        assert counts["sessions"] == counts["accounts"] == 0
        with pytest.raises(psycopg2.errors.DuplicateDatabase):
            staging.prepare(admin, baseline, approved)
        with pytest.raises(ValueError, match="offline predecessor"):
            staging.remove_retired(admin)
        feature_migration(tmp_path, monkeypatch)
        with pytest.raises(ValueError, match="Deploy main"):
            staging.promote(admin)
        with closing(psycopg2.connect(**live)) as db, db.cursor() as current:
            current.execute("UPDATE alembic_version SET version_num='test_feature'")
            db.commit()
            with (
                closing(psycopg2.connect(**candidate)) as check,
                check.cursor() as data,
            ):
                check.autocommit = True
                data.execute("UPDATE users SET name='unexpected'")
                with pytest.raises(ValueError, match="sanitization policy"):
                    staging.promote(admin)
                data.execute("UPDATE users SET name=NULL")
            with pytest.raises(ValueError, match="Drain STAGING"):
                staging.promote(admin)
            current.execute("SELECT count(*) FROM old_private_data")
            assert current.fetchone() == (0,)
        assert snapshot.validate(candidate)["revision"] == "test_feature"
        staging.promote(admin)
        assert snapshot.validate(live) == dict(counts, revision="test_feature")
        assert staging.inspect_database(cur, staging.RETIRED) == (
            True,
            False,
            staging.OFFLINE,
        )
        with closing(psycopg2.connect(**live)) as db, db.cursor() as current:
            current.execute("""
                SELECT active, (SELECT active FROM subscription),
                  (SELECT email FROM users), to_regclass('old_private_data')
                FROM slick
            """)
            assert current.fetchone() == (
                True,
                False,
                "reviewer-1@example.invalid",
                None,
            )
        cur.execute("SELECT active, notes FROM slick")
        assert cur.fetchone() == (False, "private")
        with pytest.raises(ValueError, match="offline STAGING"):
            staging.prepare(admin, baseline, approved)
        staging.remove_retired(admin)
        assert staging.inspect_database(cur, staging.RETIRED) is None
        cur.execute('DROP DATABASE "cerulean-cloud-staging-database"')


def test_staging_target_guard(monkeypatch):
    for stage in ("test", "prod20240903", "staging"):
        monkeypatch.setenv(
            "STAGING_REFRESH_INSTANCE",
            f"cerulean-338116:europe-west1:cerulean-cloud-{stage}-database-instance-abc",
        )
        monkeypatch.setenv("STAGING_REFRESH_PASSWORD", "password")
        if stage == "staging":
            assert staging.destination()["port"] == 5434
        else:
            with pytest.raises(ValueError, match="Unexpected STAGING"):
                staging.destination()
