"""Reject reconnects from old revisions after the stable TEST name changes hands."""

import os


async def check_test_route(conn):
    expected = os.getenv("TEST_DB_ROUTE")
    if (
        expected
        and await conn.fetchval("SELECT current_setting('cerulean.test_route', true)")
        != expected
    ):
        raise RuntimeError("Obsolete TEST deployment")
