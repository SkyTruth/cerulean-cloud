"""Export reviewable SQL and ORM files from the same deployed database."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import psycopg2
from alembic.script import ScriptDirectory
from psycopg2.extensions import parse_dsn

from scripts.schema_assets import FILES, input_digest
from stack.branch_database import BRANCH_ROLE, check_target


def normalize_dump(sql: str) -> str:
    """Keep SQL bodies intact while removing per-run pg_dump metadata."""
    header, start, body = sql.partition("SET statement_timeout =")
    definitions, end, footer = body.rpartition("-- PostgreSQL database dump complete")
    if not start or not end:
        raise ValueError("Incomplete or unexpected pg_dump output")

    header = re.sub(r"(?m)^(?:\\restrict \w+|-- Dumped (?:from|by) .*)\n", "", header)
    footer = re.sub(r"(?m)^\\unrestrict \w+\n?", "", footer)
    return header.rstrip() + "\n\n" + start + definitions + end + footer.rstrip() + "\n"


def generate(output: Path, environment: str) -> None:
    # Both clients use libpq. Keep the password out of process arguments.
    env = os.environ.copy()
    connection = parse_dsn(env.pop("DB_URL"))
    isolated = os.getenv("TEST_BRANCH_DATABASE")
    if environment == "test":
        if (
            not isolated
            or connection["dbname"] != isolated
            or connection["user"] != BRANCH_ROLE
        ):
            raise ValueError(
                "Expected this deployment's disposable TEST database and login"
            )
        check_target(environment, isolated, connection["password"])
        connection.setdefault("port", "5433")
    elif isolated:
        raise ValueError("Unexpected TEST database outside a TEST deployment")

    with psycopg2.connect(**connection) as db, db.cursor() as cursor:
        cursor.execute(
            "SELECT current_database(), version_num FROM public.alembic_version"
        )
        revision = ScriptDirectory("alembic").get_current_head()
        if cursor.fetchall() != [(connection["dbname"], revision)]:
            raise ValueError("Deployment database is not at the expected Alembic head")

    for name, value in connection.items():
        key = "PGDATABASE" if name == "dbname" else "PG" + name.upper()
        env[key] = value

    sql = subprocess.check_output(
        [
            "pg_dump",
            "--schema-only",
            "--no-owner",
            "--no-privileges",
            "--lock-wait-timeout=5s",
        ],
        env=env,
        text=True,
    )
    schema = normalize_dump(sql)
    output.mkdir(parents=True, exist_ok=True)
    sql_file, orm = (output / name for name in FILES)
    subprocess.run(
        [
            "sqlacodegen",
            "postgresql://",
            "--generator",
            "declarative",
            "--noviews",
            "--options",
            "noindexes",
            "--outfile",
            str(orm),
        ],
        env=env,
        check=True,
    )
    subprocess.run(["ruff", "format", str(orm)], check=True)
    compile(orm.read_text(), str(orm), "exec")
    sql_file.write_text(schema)
    manifest = {
        "environment": environment,
        "branch": os.environ["GITHUB_REF_NAME"],
        "commit": os.environ["GITHUB_SHA"],
        "revision": revision,
        "inputs_sha256": input_digest(),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Artifact staging directory")
    parser.add_argument("environment")
    args = parser.parse_args()
    generate(args.output, args.environment)
