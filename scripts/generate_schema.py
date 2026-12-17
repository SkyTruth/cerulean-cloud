"""Run python scripts/generate_schema.py from the checkout to refresh both assets.

Install requirements-schema.txt and put initdb, pg_ctl and pg_dump from the
same PostgreSQL installation on PATH. That installation must include PostGIS.
"""

import argparse
import os
import re
import shutil
import subprocess
from contextlib import chdir, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from alembic import command
from alembic.config import Config
from geoalchemy2 import Geography, Geometry
from sqlacodegen.generators import DeclarativeGenerator
from sqlalchemy import URL, Column, MetaData, create_engine, inspect
from sqlalchemy.sql.elements import ClauseElement, TextClause

if __package__:
    from .branch_db.snapshot import scratch_database
    from .schema_fixtures import aoi_fixture
else:
    from branch_db.snapshot import scratch_database
    from schema_fixtures import aoi_fixture

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "cerulean_cloud"
ORM = "database_schema.py"
SQL = "database_schema.sql"


@contextmanager
def migrated_database():
    # PGHOSTADDR can redirect libpq even when a socket path is supplied.
    env = {"PATH": os.environ["PATH"], "LC_ALL": "C"}
    with patch.dict(os.environ, env, clear=True), scratch_database() as db:
        url = URL.create(
            "postgresql",
            username=db["user"],
            database=db["dbname"],
            query={"host": db["host"], "port": str(db["port"])},
        )
        # Alembic uses ConfigParser, which treats percent-encoded paths as interpolation.
        with (
            chdir(ROOT),
            patch.dict(os.environ, DB_URL=str(url).replace("%", "%%")),
            patch("httpx.get", aoi_fixture),
        ):
            command.upgrade(Config("alembic.ini"), "head")
        yield str(url)


def normalize_dump(sql):
    # Strip per-run metadata only at the edges, preserving function bodies.
    header, start, body = sql.partition("SET statement_timeout =")
    definitions, end, footer = body.rpartition("-- PostgreSQL database dump complete")
    if not start or not end:
        raise ValueError("Incomplete or unexpected pg_dump output")
    header = re.sub(r"(?m)^(?:\\restrict \w+|-- Dumped (?:from|by) .*)\n", "", header)
    footer = re.sub(r"(?m)^\\unrestrict \w+\n?", "", footer)
    return header.rstrip() + "\n\n" + start + definitions + end + footer.rstrip() + "\n"


class CeruleanGenerator(DeclarativeGenerator):
    def generate_base(self):
        super().generate_base()
        self.views = set(inspect(self.bind).get_view_names())
        self.add_literal_import("sqlalchemy", "MetaData")
        self.base.declarations.append("\nview_metadata = MetaData()")

    def render_table(self, table):
        # Keep Base.metadata.create_all() safe for table-only test fixtures.
        if table.name in self.views:
            with patch.object(self.base, "metadata_ref", "view_metadata"):
                return super().render_table(table)
        return super().render_table(table)

    def render_index(self, index):
        # sqlacodegen 4.0.4 renders index.columns, which omits SQL expressions.
        if not index.expressions:
            raise ValueError(f"No index expressions in {index.name}")
        if (
            len(index.columns) == len(index.expressions)
            and all(isinstance(term, Column) for term in index.expressions)
            and not any(isinstance(v, ClauseElement) for v in index.kwargs.values())
        ):
            return super().render_index(index)

        args = [repr(index.name)]
        opclasses = index.kwargs.get("postgresql_ops", {})
        for term in index.expressions:
            if isinstance(term, Column):
                args.append(repr(term.name))
            elif isinstance(term, TextClause) and term.text.strip():
                self.add_literal_import("sqlalchemy", "text")
                sql = f"({term.text})"
                # TextClause has no column key for the dialect's opclass lookup.
                if opclass := opclasses.get(term.text):
                    sql += " " + self.bind.dialect.identifier_preparer.quote(opclass)
                args.append(f"text({sql!r})")
            else:
                raise ValueError(f"Unsupported index expression in {index.name}")
        if index.unique:
            args.append("unique=True")
        for key, value in sorted(index.kwargs.items()):
            if isinstance(value, TextClause):
                self.add_literal_import("sqlalchemy", "text")
                args.append(f"{key}=text({value.text!r})")
            elif isinstance(value, ClauseElement):
                raise ValueError(f"Unsupported {key} in {index.name}")
            elif value not in ([], {}):
                args.append(f"{key}={value!r}")
        return f"Index({', '.join(args)})"


# Query identities follow the current view definitions, not PostgreSQL PKs.
# slick_plus has one row per slick, repeat_source groups by source, and
# uq_slick_to_source_slick_source guarantees the pair used by source_plus.
VIEW_MODELS = """
# Query these views only. Use Alembic for DDL.
class SlickPlus(Base):
    __table__ = t_slick_plus
    __mapper_args__ = {"primary_key": [t_slick_plus.c.id]}

class SourcePlus(Base):
    __table__ = t_source_plus
    __mapper_args__ = {"primary_key": [t_source_plus.c.slick_id, t_source_plus.c.source_id]}

class RepeatSource(Base):
    __table__ = t_repeat_source
    __mapper_args__ = {"primary_key": [t_repeat_source.c.source_id]}
"""

DEFINITIONS = """
WITH extensions AS (
    SELECT classid, objid FROM pg_depend WHERE deptype = 'e'
)
SELECT 'FUNCTION ' || p.oid::regprocedure::text, pg_get_functiondef(p.oid)
FROM pg_proc p
WHERE p.pronamespace = 'public'::regnamespace AND p.prokind = 'f'
  AND NOT EXISTS (SELECT FROM extensions
                  WHERE classid = 'pg_proc'::regclass AND objid = p.oid)
UNION ALL
SELECT 'TRIGGER ' || tgname || ' ON ' || tgrelid::regclass::text, pg_get_triggerdef(t.oid)
FROM pg_trigger t JOIN pg_class c ON c.oid = t.tgrelid
WHERE c.relnamespace = 'public'::regnamespace AND NOT t.tgisinternal
  AND NOT EXISTS (SELECT FROM extensions
                  WHERE classid = 'pg_trigger'::regclass AND objid = t.oid)
UNION ALL
SELECT 'VIEW ' || c.relname, pg_get_viewdef(c.oid)
FROM pg_class c
WHERE c.relnamespace = 'public'::regnamespace AND c.relkind = 'v'
  AND NOT EXISTS (SELECT FROM extensions
                  WHERE classid = 'pg_class'::regclass AND objid = c.oid)
ORDER BY 1
"""


def render_schema(conn):
    metadata = MetaData()
    # Prevent sqlacodegen from folding partial ix_* indexes into index=True.
    metadata.naming_convention = {}
    metadata.reflect(conn, views=True)
    # GeoAlchemy2 would add implicit indexes alongside the reflected GiST indexes.
    for table in metadata.tables.values():
        for col in table.c:
            if isinstance(col.type, (Geometry, Geography)):
                col.type.spatial_index = False
    source = CeruleanGenerator(metadata, conn, []).generate()
    if not source.strip():
        raise ValueError("sqlacodegen produced an empty module")
    notes = ["# Application SQL from PostgreSQL for reference only."]
    for label, definition in conn.exec_driver_sql(DEFINITIONS):
        notes.extend("# " + line for line in (label + "\n" + definition).splitlines())
        notes.append("")
    return (
        '"""Generated by scripts/generate_schema.py. Edit Alembic migrations to change the schema."""\n\n'
        + source
        + VIEW_MODELS
        + "\n".join(notes)
    )


def export_schema(url, folder):
    orm = folder / ORM
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            orm.write_text(render_schema(conn))
    finally:
        engine.dispose()
    subprocess.run(["ruff", "format", "--isolated", str(orm)], check=True)
    compile(orm.read_text(), ORM, "exec")
    sql = subprocess.check_output(
        ["pg_dump", "--schema-only", "--no-owner", "--no-privileges", url],
        text=True,
    )
    (folder / SQL).write_text(normalize_dump(sql))


def generate():
    for tool in ("initdb", "pg_ctl", "pg_dump", "ruff"):
        if not shutil.which(tool):
            raise SystemExit(f"Missing {tool} on PATH. See --help for prerequisites.")

    with TemporaryDirectory(dir=OUTPUT) as tmp:
        folder = Path(tmp)
        with migrated_database() as url:
            export_schema(url, folder)

        # Publish only after both exports and database cleanup succeed.
        backup = folder / "previous.py"
        shutil.copy2(OUTPUT / ORM, backup)
        (folder / ORM).replace(OUTPUT / ORM)
        try:
            (folder / SQL).replace(OUTPUT / SQL)
        except OSError:
            backup.replace(OUTPUT / ORM)
            raise
    print(f"Updated {OUTPUT / ORM} and local SQL export {OUTPUT / SQL}.")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    generate()
