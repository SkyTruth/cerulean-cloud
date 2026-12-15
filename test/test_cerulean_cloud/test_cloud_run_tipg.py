"""Public and staff TiPG collections must be explicitly allowlisted."""

import importlib
import json
from pathlib import Path

import httpx
import pytest
from alembic import command
from alembic.config import Config

from stack.tipg_staff_access import STAFF_TABLES


@pytest.mark.asyncio
async def test_catalog_uses_allowlists(postgresql, monkeypatch):
    monkeypatch.setenv(
        "DATABASE_URL",
        f"postgresql://{postgresql.info.user}@{postgresql.info.host}:"
        f"{postgresql.info.port}/{postgresql.info.dbname}",
    )
    monkeypatch.setenv("TIPG_DB_TABLES", '["public.slick_plus"]')
    monkeypatch.delenv("TIPG_DB_FUNCTIONS", raising=False)
    monkeypatch.setenv("TIPG_DB_ONLY_SPATIAL_TABLES", "false")
    monkeypatch.setenv("TIPG_DB_SPATIAL_EXTENT", "false")
    monkeypatch.setenv("TIPG_DB_DATETIME_EXTENT", "false")
    with postgresql.cursor() as cursor:
        cursor.execute(
            """
            CREATE EXTENSION postgis;
            CREATE TABLE slick_plus (id integer PRIMARY KEY);
            CREATE TABLE new_private_table (id integer PRIMARY KEY);
            CREATE FUNCTION new_private_function(cls_id bigint DEFAULT 1)
                RETURNS TABLE(id integer) LANGUAGE sql AS $$ SELECT 1 $$;
            """
        )
    postgresql.commit()

    from cerulean_cloud.cloud_run_tipg import handler
    from scripts.branch_db.cutover import mark

    handler = importlib.reload(handler)
    mark(postgresql, postgresql.info.dbname, "cerulean-test-v2:pending:1_1:feature")
    postgresql.commit()
    monkeypatch.setenv("TEST_DB_ROUTE", "1_1")
    async with handler.lifespan(handler.app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=handler.app), base_url="http://test"
        ) as client:
            response = await client.get("/collections?f=json")
            assert [c["id"] for c in response.json()["collections"]] == [
                "public.slick_plus"
            ]
            response = await client.get("/collections/public.new_private_table/items")
            assert response.status_code == 404
        monkeypatch.setenv("TEST_DB_ROUTE", "2_1")
        with pytest.raises(RuntimeError, match="Obsolete TEST"):
            async with handler.app.state.pool.acquire():
                pytest.fail("old TiPG revision acquired the new deployment")


@pytest.mark.asyncio
async def test_staff_catalog_with_shared_database_login(postgresql, monkeypatch):
    """Publish only staff tables, privately, though the login can read every table."""
    info = postgresql.info
    database_url = f"postgresql://{info.user}@{info.host}:{info.port}/{info.dbname}"
    monkeypatch.setenv("DB_URL", database_url)
    root = Path(__file__).resolve().parents[2]
    command.upgrade(Config(str(root / "alembic.ini")), "3c4693517ef6")
    monkeypatch.setenv("DATABASE_URL", database_url)
    staff_tables = {f"public.{table}" for table in STAFF_TABLES}
    monkeypatch.setenv("TIPG_DB_TABLES", json.dumps(sorted(staff_tables)))
    monkeypatch.setenv("TIPG_DB_FUNCTIONS", "[]")
    monkeypatch.setenv("TIPG_DB_ONLY_SPATIAL_TABLES", "false")
    monkeypatch.setenv("TIPG_CACHECONTROL", "private, no-store")
    from cerulean_cloud.cloud_run_tipg import handler

    handler = importlib.reload(handler)
    async with (
        handler.lifespan(handler.app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=handler.app), base_url="http://test"
        ) as client,
    ):
        pool = handler.app.state.pool
        assert (await client.get("/register")).status_code == 200
        assert handler.app.state.pool is pool
        response = await client.get("/collections?limit=100")
        assert response.headers["cache-control"] == "private, no-store"
        assert {c["id"] for c in response.json()["collections"]} == staff_tables
        for table in ("users", "accounts", "sessions", "subscription", "aoi_user"):
            response = await client.get(f"/collections/public.{table}/items")
            assert response.status_code == 404
