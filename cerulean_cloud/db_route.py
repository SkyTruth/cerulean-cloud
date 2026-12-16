"""Reject reconnects from old revisions after the stable TEST name changes hands."""

import os
import re

MARKER = "cerulean-test-v2"
DATABASE_COMMENT = """
    SELECT pg_catalog.shobj_description(oid, 'pg_database')
    FROM pg_catalog.pg_database WHERE datname = pg_catalog.current_database()
"""


async def check_test_route(conn):
    expected = os.getenv("TEST_DB_ROUTE")
    if not expected:
        return
    # The switch writes this comment in the same transaction as the renames.
    # Services connect before health checks move pending/restoring to live.
    comment = await conn.fetchval(DATABASE_COMMENT)
    match = re.fullmatch(
        rf"{MARKER}:(?:pending|restoring|live):([0-9]+_[0-9]+):[a-zA-Z0-9_]{{1,32}}",
        comment or "",
    )
    if not match or match[1] != expected:
        raise RuntimeError("Obsolete TEST deployment")
