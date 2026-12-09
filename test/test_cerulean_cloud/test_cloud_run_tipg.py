"""TiPG catalog isolation and refresh coverage."""

import importlib
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
import tipg.collections

from cerulean_cloud.cloud_run_tipg import handler

PG_CTL = Path(__file__).resolve().parents[2] / ".conda" / "ceru-ci" / "bin" / "pg_ctl"


@pytest.mark.skipif(
    not PG_CTL.exists(), reason="canonical ceru-ci PostgreSQL pg_ctl is unavailable"
)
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

    importlib.reload(handler)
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


@pytest.fixture
def database_mocks(monkeypatch):
    pool = SimpleNamespace(close=AsyncMock())

    async def connect(app, **kwargs):
        app.state.pool = pool

    connect_mock = AsyncMock(side_effect=connect)
    index_mock = AsyncMock(return_value=[])
    monkeypatch.setattr(handler, "connect_to_db", connect_mock)
    monkeypatch.setattr(handler, "close_db_connection", AsyncMock())
    monkeypatch.setattr(tipg.collections, "pg_get_collection_index", index_mock)
    monkeypatch.setenv("SECRET_API_KEY", "test-api-key")
    monkeypatch.setenv("RESTRICTED_COLLECTIONS", '["public.slick"]')
    return connect_mock, index_mock, pool


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["GET", "POST"])
@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "test-api-key"}])
async def test_register_endpoint_is_removed(database_mocks, method, headers):
    connect_mock, index_mock, pool = database_mocks
    async with handler.lifespan(handler.app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=handler.app),
            base_url="http://test",
        ) as client:
            for _ in range(3):
                response = await client.request(method, "/register", headers=headers)
                assert response.status_code == 404

        connect_mock.assert_awaited_once()
        index_mock.assert_awaited_once_with(pool, settings=handler.db_settings)
        assert handler.app.state.pool is pool


@pytest.mark.asyncio
async def test_catalog_refresh_reuses_startup_pool(database_mocks):
    connect_mock, index_mock, pool = database_mocks
    new_collection = SimpleNamespace(id="public.slick_plus")
    index_mock.side_effect = [[], [new_collection]]

    async with handler.lifespan(handler.app):
        assert handler.app.state.collection_catalog["collections"] == {}
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=handler.app),
            base_url="http://test",
        ) as client:
            response = await client.get("/health")
            assert response.status_code == 200
            assert response.json() == {"ping": "pong!"}
            index_mock.assert_awaited_once()

            handler.app.state.collection_catalog["last_updated"] = (
                datetime.now() - timedelta(minutes=6)
            )
            response = await client.get("/health")
            assert response.status_code == 200

        assert handler.app.state.collection_catalog["collections"] == {
            "public.slick_plus": new_collection
        }
        assert index_mock.await_count == 2
        index_mock.assert_awaited_with(pool, settings=handler.db_settings)
        connect_mock.assert_awaited_once()
        assert handler.app.state.pool is pool
