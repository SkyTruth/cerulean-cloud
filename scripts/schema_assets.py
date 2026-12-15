"""Shared identity of the deploy-generated schema files."""

import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ("database_schema.sql", "database_schema.py")
INPUTS = (
    "alembic",
    "alembic.ini",
    "scripts/generate_schema.py",
    "scripts/schema_assets.py",
    "requirements-schema.txt",
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def input_digest():
    # Tree entries include paths and Git blob IDs, independent of the branch tip.
    entries = git("ls-tree", "-r", "HEAD", "--", *INPUTS)
    return hashlib.sha256(entries.encode()).hexdigest()
