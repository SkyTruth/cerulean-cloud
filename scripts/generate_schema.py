"""Run python scripts/generate_schema.py from the checkout to refresh both assets.

Install requirements-schema.txt and put initdb, pg_ctl and pg_dump from
PostgreSQL 18 with PostGIS on PATH.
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

try:
    from alembic import command
    from alembic.config import Config
    from geoalchemy2 import Geography, Geometry
    from sqlacodegen.generators import DeclarativeGenerator
    from sqlalchemy import URL, Column, MetaData, create_engine, inspect
    from sqlalchemy.sql.elements import ClauseElement, TextClause, UnaryExpression
    from sqlalchemy.sql.operators import desc_op

    if __package__:
        from .branch_db.snapshot import scratch_database
        from .schema_fixtures import aoi_fixture
    else:
        from branch_db.snapshot import scratch_database
        from schema_fixtures import aoi_fixture
except ModuleNotFoundError as exc:
    if __name__ != "__main__":
        raise
    raise SystemExit(
        f"{exc}. Activate the schema environment and run "
        "python -m pip install -r requirements-schema.txt."
    ) from exc

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "cerulean_cloud"
ORM = "database_schema.py"
SQL = "database_schema.sql"
POSTGRES_MAJOR = 18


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
            elif (
                isinstance(term, UnaryExpression)
                and term.modifier is desc_op
                and isinstance(term.element, Column)
            ):
                self.add_literal_import("sqlalchemy", "text")
                column = self.bind.dialect.identifier_preparer.quote(term.element.name)
                args.append(f"text({column + ' DESC'!r})")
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


# PostgreSQL views lack primary keys. These identities follow the joins and
# grouping in the views, including uq_slick_to_source_slick_source for the pair.
VIEW_MODELS = {
    "slick_plus": ("SlickPlus", ("id",)),
    "source_plus": ("SourcePlus", ("slick_id", "source_id")),
    "repeat_source": ("RepeatSource", ("source_id",)),
}


def render_view_models(generator):
    lines = ["", "# Query these views only. Use Alembic for DDL."]
    for name, (model, keys) in VIEW_MODELS.items():
        if name not in generator.views:
            raise ValueError(f"Missing view {name}. Update VIEW_MODELS for {model}.")
        for key in keys:
            if key not in generator.metadata.tables[name].c:
                raise ValueError(
                    f"Missing view column {name}.{key}. Update VIEW_MODELS for {model}."
                )
        identity = ", ".join(f"t_{name}.c.{key}" for key in keys)
        lines.extend(
            [
                f"class {model}(Base):",
                f"    __table__ = t_{name}",
                f'    __mapper_args__ = {{"primary_key": [{identity}]}}',
                "",
            ]
        )
    return "\n".join(lines)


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
    generator = CeruleanGenerator(metadata, conn, [])
    source = generator.generate()
    if not source.strip():
        raise ValueError("sqlacodegen produced an empty module")
    return (
        '"""Generated by scripts/generate_schema.py. Edit Alembic migrations to change the schema."""\n\n'
        "# EditTheDatabase: review the other markers in the repository before regenerating.\n"
        + source
        + render_view_models(generator)
    )


def export_schema(url, folder):
    orm = folder / ORM
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            # PostgreSQL can render the same schema differently across majors.
            major = conn.dialect.server_version_info[0]
            if major != POSTGRES_MAJOR:
                raise SystemExit(
                    f"Schema generation needs PostgreSQL {POSTGRES_MAJOR}, found {major}. "
                    "Check initdb and pg_ctl on PATH."
                )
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


def generate(*, check=False, pre_commit=False):
    for tool in ("initdb", "pg_ctl", "pg_dump", "ruff"):
        if not shutil.which(tool):
            raise SystemExit(f"Missing {tool} on PATH. See --help for prerequisites.")

    orm = OUTPUT / ORM
    with TemporaryDirectory(dir=None if check else OUTPUT) as tmp:
        folder = Path(tmp)
        with migrated_database() as url:
            export_schema(url, folder)

        changed = [
            name
            for name in (ORM, SQL)
            if not (OUTPUT / name).is_file()
            or (OUTPUT / name).read_bytes() != (folder / name).read_bytes()
        ]
        if check:
            if changed:
                raise SystemExit(
                    f"Missing or stale schema files: {', '.join(changed)}. "
                    "Run python scripts/generate_schema.py and commit the regenerated files."
                )
            print(f"{ORM} and {SQL} are up to date.")
            return

        # Publish only after both exports and database cleanup succeed.
        backup = folder / "previous.py"
        if orm.exists():
            shutil.copy2(orm, backup)
        (folder / ORM).replace(orm)
        try:
            (folder / SQL).replace(OUTPUT / SQL)
        except OSError:
            if backup.exists():
                backup.replace(orm)
            else:
                orm.unlink()
            raise
    if pre_commit and changed:
        raise SystemExit(
            f"Schema changes detected in {', '.join(changed)}. "
            "Review and stage the changes, then commit again. "
            "If pre-commit rolls them back, set aside conflicting local edits and retry."
        )
    print(f"Regenerated {ORM} and {SQL}.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Fail if either schema file is missing or stale. Write neither export.",
    )
    mode.add_argument(
        "--pre-commit",
        action="store_true",
        help="Refresh both schema files and stop the commit if either changed.",
    )
    args = parser.parse_args(argv)
    generate(check=args.check, pre_commit=args.pre_commit)


if __name__ == "__main__":
    main()
