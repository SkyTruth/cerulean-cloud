"""Compare the generated Python and SQL with a disposable Alembic database."""

import importlib.util
import os
import re
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

import httpx
import pytest
import sqlalchemy as sa
import yaml
from alembic.script import ScriptDirectory
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateIndex

from scripts import generate_schema as schema

VIEW_ROWS = Path(__file__).parent / "fixtures" / "schema_views.sql"


@pytest.fixture(scope="module")
def engine():
    with schema.migrated_database() as url:
        engine = sa.create_engine(url)
        try:
            yield engine
        finally:
            engine.dispose()


@pytest.fixture
def conn(engine):
    # Closing rolls back the synthetic rows and any DDL, including on failure.
    with engine.connect() as connection:
        yield connection


@pytest.fixture(scope="module")
def exports(engine, tmp_path_factory):
    folder = tmp_path_factory.mktemp("schema")
    schema.export_schema(str(engine.url), folder)
    return folder


@pytest.fixture(scope="module")
def db(exports):
    spec = importlib.util.spec_from_file_location(
        "generated_schema", exports / schema.ORM
    )
    module = importlib.util.module_from_spec(spec)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        module.Base.registry.configure()
        yield module


def test_relations_match_head(conn, db):
    revision = conn.exec_driver_sql(
        "SELECT version_num FROM alembic_version"
    ).scalar_one()
    assert revision == ScriptDirectory("alembic").get_current_head()
    catalog = sa.MetaData()
    catalog.reflect(conn, views=True)
    tables = db.Base.metadata.tables
    views = db.view_metadata.tables
    inspector = sa.inspect(conn)
    assert set(views) == set(inspector.get_view_names())
    assert set(tables) == set(inspector.get_table_names()) - {"alembic_version"}
    assert db.t_aoi_chunks is tables["aoi_chunks"]
    assert db.t_slick_to_aoi is tables["slick_to_aoi"]
    assert db.SpatialRefSys.__table__ is tables["spatial_ref_sys"]

    def shape(table):
        return {c.name: (c.type.compile(conn.dialect), c.nullable) for c in table.c}

    def foreign_keys(table):
        return {
            tuple((fk.parent.name, fk.target_fullname) for fk in constraint.elements)
            for constraint in table.foreign_key_constraints
        }

    mappers = db.Base.registry.mappers
    models = {m.local_table: m.class_ for m in mappers}
    for name, table in {**tables, **views}.items():
        expected = catalog.tables[name]
        assert shape(table) == shape(expected), name
        assert table.primary_key.columns.keys() == expected.primary_key.columns.keys()
        assert foreign_keys(table) == foreign_keys(expected), name
        for col in expected.c:
            if isinstance(col.type, ARRAY):
                assert isinstance(table.c[col.name].type, ARRAY)
        query = sa.select(models.get(table, table)).limit(0)
        assert conn.execute(query).all() == []

    assert db.Slick.slick_to_source.property.mapper.class_ is db.SlickToSource
    assert db.SlickToSource.source_.property.mapper.class_ is db.Source
    assert views["geometry_columns"] not in models
    assert views["geography_columns"] not in models


def test_create_all_only_builds_tables(postgresql, db):
    info = postgresql.info
    engine = sa.create_engine(
        sa.URL.create(
            "postgresql",
            username=info.user,
            host=info.host,
            port=info.port,
            database=info.dbname,
        )
    )
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql("CREATE EXTENSION postgis")
            extension_views = set(sa.inspect(conn).get_view_names())
            db.Base.metadata.create_all(conn)
            inspector = sa.inspect(conn)
            assert set(inspector.get_table_names()) == set(db.Base.metadata.tables)
            assert set(inspector.get_view_names()) == extension_views
            assert set(db.view_metadata.tables).isdisjoint(inspector.get_table_names())
    finally:
        engine.dispose()


def test_view_identities(conn, db):
    conn.exec_driver_sql(VIEW_ROWS.read_text())
    with Session(conn) as session:
        for model, table, keys, expected in (
            (db.SlickPlus, db.t_slick_plus, ["id"], [(-12,), (-11,)]),
            (
                db.SourcePlus,
                db.t_source_plus,
                ["slick_id", "source_id"],
                [(-12, -21), (-11, -22), (-11, -21)],
            ),
            (db.RepeatSource, db.t_repeat_source, ["source_id"], [(-22,), (-21,)]),
        ):
            assert model.__table__ is table
            assert not table.primary_key
            assert [c.name for c in sa.inspect(model).primary_key] == keys
            rows = session.execute(sa.select(table)).mappings().all()
            objects = session.scalars(sa.select(model)).all()
            assert sorted(tuple(row[k] for k in keys) for row in rows) == expected
            assert sorted(sa.inspect(obj).identity for obj in objects) == expected
            assert len({id(obj) for obj in objects}) == len(expected)


@pytest.mark.parametrize(
    "ddl, missing",
    [
        ("ALTER VIEW slick_plus RENAME TO moved_slicks", "slick_plus"),
        (
            "ALTER VIEW source_plus RENAME COLUMN slick_id TO moved_id",
            "source_plus.slick_id",
        ),
    ],
)
def test_invalid_view_mapping_stops_generation(conn, ddl, missing):
    conn.exec_driver_sql(ddl)
    with pytest.raises(ValueError, match=rf"{re.escape(missing)}.*VIEW_MODELS"):
        schema.render_schema(conn)


INDEXES = """
SELECT idx.relname, pg_get_indexdef(idx.oid), con.oid IS NOT NULL
FROM pg_index i
JOIN pg_class idx ON idx.oid = i.indexrelid
JOIN pg_class t ON t.oid = i.indrelid
LEFT JOIN pg_constraint con ON con.conindid = idx.oid AND con.contype IN ('p','u','x')
WHERE t.relnamespace = 'public'::regnamespace AND t.relname <> 'alembic_version'
  AND NOT EXISTS (SELECT FROM pg_depend d WHERE d.classid = 'pg_class'::regclass
                  AND d.objid = t.oid AND d.deptype = 'e')
"""


def assert_index_matches(conn, index, definition):
    name = conn.dialect.identifier_preparer.quote(index.name)
    savepoint = conn.begin_nested()
    try:
        conn.exec_driver_sql(f"ALTER INDEX public.{name} RENAME TO original_index")
        conn.execute(CreateIndex(index))
        recreated = conn.scalar(
            sa.text("SELECT pg_get_indexdef(to_regclass(:name))"),
            {"name": f"public.{name}"},
        )
        assert recreated == definition, index.name
    finally:
        savepoint.rollback()


def test_indexes_match_postgresql(conn, db, monkeypatch):
    rows = conn.exec_driver_sql(INDEXES).all()
    tables = [
        t for t in db.Base.metadata.tables.values() if t.name != "spatial_ref_sys"
    ]
    indexes = [idx for table in tables for idx in table.indexes]
    names = [idx.name for idx in indexes]
    assert len(names) == len(set(names))
    standalone = {name: ddl for name, ddl, backed in rows if not backed}
    assert set(names) == set(standalone)
    constraints = {
        c.name
        for table in tables
        for c in table.constraints
        if c.name and isinstance(c, (sa.PrimaryKeyConstraint, sa.UniqueConstraint))
    }
    assert {name for name, _, backed in rows if backed} == constraints
    for index in indexes:
        assert_index_matches(conn, index, standalone[index.name])

    # Same names and counts, wrong definitions. Both must fail the server check.
    by_name = {idx.name: idx for idx in indexes}
    partial = by_name["idx_aoi_i18n_locale_published"]
    monkeypatch.setitem(
        partial.dialect_options["postgresql"], "where", "status = 'draft'"
    )
    compound = by_name["idx_source_ext_id_type"]
    monkeypatch.setattr(compound, "expressions", compound.expressions[:1])
    for wrong in (partial, compound):
        with pytest.raises(AssertionError, match=wrong.name):
            assert_index_matches(conn, wrong, standalone[wrong.name])


def test_mixed_index_round_trip(conn):
    conn.exec_driver_sql("""
        CREATE TABLE mixed (a integer, b text, c integer, d text);
        CREATE UNIQUE INDEX mixed_idx ON mixed (a, lower(b || 'x''y') text_pattern_ops, c DESC)
            INCLUDE (d) WITH (fillfactor=80) WHERE a > 1;
    """)
    expected = conn.exec_driver_sql(
        "SELECT pg_get_indexdef('mixed_idx'::regclass)"
    ).scalar_one()
    metadata = sa.MetaData()
    metadata.reflect(conn, only=["mixed"])
    source = schema.CeruleanGenerator(metadata, conn, []).generate()
    namespace = {}
    exec(source, namespace)
    (index,) = namespace["t_mixed"].indexes
    assert_index_matches(conn, index, expected)


def test_application_definitions_live_only_in_sql(conn, exports, postgresql):
    dump = (exports / schema.SQL).read_text()
    assert "CREATE TABLE public.alembic_version" in dump
    assert "COPY public." not in dump
    assert "\\restrict " not in dump
    assert "\\unrestrict " not in dump

    # Restore the actual dump and compare definitions with the migrated database.
    # pg_dump clears search_path, which affects how PostgreSQL renders names.
    postgresql.execute(dump)
    postgresql.execute("SET search_path TO public")
    definitions = """
        SELECT pg_get_functiondef(p.oid) FROM pg_proc p
        WHERE p.pronamespace = 'public'::regnamespace AND p.prokind = 'f'
          AND NOT EXISTS (SELECT FROM pg_depend d WHERE d.classid = 'pg_proc'::regclass
                          AND d.objid = p.oid AND d.deptype = 'e')
        UNION ALL
        SELECT pg_get_triggerdef(t.oid) FROM pg_trigger t JOIN pg_class c ON c.oid = t.tgrelid
        WHERE c.relnamespace = 'public'::regnamespace AND NOT t.tgisinternal
        UNION ALL
        SELECT viewname || ' ' || definition FROM pg_views WHERE schemaname = 'public'
    """
    expected = conn.exec_driver_sql(definitions).scalars().all()
    restored = [row[0] for row in postgresql.execute(definitions)]
    assert sorted(restored) == sorted(expected)

    source = (exports / schema.ORM).read_text()
    assert "# Application SQL" not in source
    assert not re.search(r"^# (FUNCTION|TRIGGER|VIEW) ", source, re.M)


def test_normalize_dump_preserves_body():
    body = "SET statement_timeout = 0;\nSELECT $$\n-- Dumped by example\n\\restrict x\n$$;\n"
    end = "-- PostgreSQL database dump complete"
    raw = (
        f"-- header\n\\restrict x\n-- Dumped by pg_dump\n{body}{end}\n\\unrestrict x\n"
    )
    assert schema.normalize_dump(raw) == f"-- header\n\n{body}{end}\n"
    with pytest.raises(ValueError, match="Incomplete"):
        schema.normalize_dump(raw.split(end)[0])


@pytest.mark.parametrize("existing", [True, False])
def test_repeat_generation_is_identical(exports, tmp_path, monkeypatch, existing):
    monkeypatch.setattr(schema, "OUTPUT", tmp_path)
    monkeypatch.setenv("DB_URL", "unused")
    monkeypatch.setenv("PGHOSTADDR", "invalid")
    if existing:
        (tmp_path / schema.ORM).write_text("previous")
    schema.main([])
    assert os.environ["DB_URL"] == "unused"
    assert os.environ["PGHOSTADDR"] == "invalid"
    for name in (schema.ORM, schema.SQL):
        assert (tmp_path / name).read_bytes() == (exports / name).read_bytes()


def test_hook_rejects_untracked_revisions_only_for_staged_migrations(tmp_path):
    # Run just the local hook in an isolated repo. No remote hooks or database needed.
    config = yaml.safe_load((schema.ROOT / ".pre-commit-config.yaml").read_text())
    local = [repo for repo in config["repos"] if repo["repo"] == "local"]
    (tmp_path / ".pre-commit-config.yaml").write_text(yaml.safe_dump({"repos": local}))
    env = {
        k: v for k, v in os.environ.items() if not k.startswith("GIT_") and k != "SKIP"
    }
    env["PRE_COMMIT_HOME"] = str(tmp_path / "hooks")

    def run(*args, check=True):
        return subprocess.run(
            args, cwd=tmp_path, env=env, text=True, capture_output=True, check=check
        )

    run("git", "init", "-q")
    hook = (sys.executable, "-m", "pre_commit", "run", "cerulean-schema")
    marker = tmp_path / "called"
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/generate_schema.py").write_text(
        "from pathlib import Path\nimport sys\n"
        "assert sys.argv[1:] == ['--pre-commit']\nPath('called').touch()\n"
    )
    versions = tmp_path / "alembic/versions"
    versions.mkdir(parents=True)
    (versions / "draft.py").touch()
    (versions / "revision.py").touch()
    (versions / "notes.txt").touch()
    run("git", "add", ".pre-commit-config.yaml")
    run(*hook)
    assert not marker.exists()

    run("git", "add", "alembic/versions/revision.py")
    result = run(*hook, check=False)
    assert result.returncode == 1
    assert "alembic/versions/draft.py" in result.stdout
    assert not marker.exists()

    (versions / "draft.py").rename(tmp_path / "draft.py")
    run(*hook)
    assert marker.exists()


@pytest.mark.parametrize("name", [schema.ORM, schema.SQL])
@pytest.mark.parametrize("previous", [None, b"stale"])
def test_check_and_pre_commit_sync_both_files(
    engine, exports, tmp_path, monkeypatch, name, previous
):
    monkeypatch.setattr(schema, "OUTPUT", tmp_path)
    monkeypatch.setattr(
        schema, "migrated_database", lambda: nullcontext(str(engine.url))
    )
    expected = {
        file: (exports / file).read_bytes() for file in (schema.ORM, schema.SQL)
    }
    for file, content in expected.items():
        if file != name:
            (tmp_path / file).write_bytes(content)
    if previous is not None:
        (tmp_path / name).write_bytes(previous)

    def snapshot():
        return {p.name: (p.read_bytes(), p.stat().st_ino) for p in tmp_path.iterdir()}

    before = snapshot()
    with pytest.raises(SystemExit, match=name):
        schema.main(["--check"])
    assert snapshot() == before

    with pytest.raises(SystemExit, match="Review and stage"):
        schema.main(["--pre-commit"])
    after = snapshot()
    assert {file: data for file, (data, _) in after.items()} == expected
    # Even a SQL-only change refreshes both files from the same database.
    assert all(after[file][1] != inode for file, (_, inode) in before.items())
    schema.main(["--check"])
    assert snapshot() == after
    schema.main(["--pre-commit"])
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == expected


def test_schema_modes_are_exclusive():
    with pytest.raises(SystemExit) as error:
        schema.main(["--check", "--pre-commit"])
    assert error.value.code == 2


@pytest.mark.parametrize("mode", ["--check", "--pre-commit"])
def test_schema_sync_rejects_different_postgres_major(
    conn, tmp_path, monkeypatch, mode
):
    monkeypatch.setattr(schema, "OUTPUT", tmp_path)
    monkeypatch.setattr(
        schema, "migrated_database", lambda: nullcontext(str(conn.engine.url))
    )
    major = conn.dialect.server_version_info[0]
    monkeypatch.setattr(schema, "POSTGRES_MAJOR", major + 1)
    with pytest.raises(SystemExit, match=f"PostgreSQL {major + 1}, found {major}"):
        schema.main([mode])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "failure", ["expression", "dump", "replace", "replace_missing"]
)
def test_failure_cleans_up_and_preserves_previous_pair(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(schema, "OUTPUT", tmp_path)
    previous = {schema.ORM: "previous Python", schema.SQL: "previous SQL"}
    if failure == "replace_missing":
        del previous[schema.ORM]
    for name, value in previous.items():
        (tmp_path / name).write_text(value)

    export = schema.export_schema
    replace = Path.replace
    sockets = []

    def track_export(url, folder):
        sockets.append(Path(sa.make_url(url).query["host"]))
        assert "DB_URL" not in os.environ
        export(url, folder)

    def fail_replace(path, destination):
        assert not sockets[0].exists()
        if destination == tmp_path / schema.SQL:
            assert (tmp_path / schema.ORM).read_text() != previous.get(schema.ORM)
            raise OSError("second replacement")
        return replace(path, destination)

    def unsupported(generator):
        return generator.render_index(
            sa.Index("unsupported_idx", sa.func.lower(sa.column("name")))
        )

    monkeypatch.setattr(schema, "export_schema", track_export)
    if failure in ("replace", "replace_missing"):
        monkeypatch.setattr(Path, "replace", fail_replace)
        error, message = OSError, "second replacement"
    elif failure == "dump":
        monkeypatch.setattr(
            schema.subprocess, "check_output", lambda *args, **kw: "truncated"
        )
        error, message = ValueError, "Incomplete"
    else:
        monkeypatch.setattr(schema.CeruleanGenerator, "generate", unsupported)
        error, message = ValueError, "unsupported_idx"

    with pytest.raises(error, match=message):
        schema.generate()
    assert not sockets[0].exists()
    assert {p.name: p.read_text() for p in tmp_path.iterdir()} == previous


def test_unknown_aoi_request_is_rejected(monkeypatch):
    def upgrade(config, target):
        assert target == "head"
        assert os.environ["DB_URL"].startswith("postgresql://postgres@")
        httpx.get("https://example.invalid/unexpected.geojson")

    monkeypatch.setattr(schema.command, "upgrade", upgrade)
    with pytest.raises(ValueError, match="No local migration fixture"):
        with schema.migrated_database():
            pytest.fail("Unexpected download succeeded")
