"""Public TiPG collections must be explicitly allowlisted."""

import importlib
import json
from contextlib import closing
from pathlib import Path

import httpx
import psycopg2
import pytest
from alembic import command
from alembic.config import Config

from scripts.configure_tipg_staff_reader import configure_reader
from stack.tipg_staff_access import READER, STAFF_TABLES

PRIVATE = (
    "users",
    "accounts",
    "sessions",
    "verifications",
    "subscription",
    "filter",
    "aoi_user",
    "hitl_request",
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

    from cerulean_cloud.cloud_run_tipg import handler

    handler = importlib.reload(handler)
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
            assert (
                await client.get("/collections/public.slick/items")
            ).status_code == 404


@pytest.mark.parametrize("key", [None, "", "  "])
def test_staff_requires_key_at_startup(monkeypatch, key):
    from cerulean_cloud.cloud_run_tipg.staff import create_app

    monkeypatch.delenv("TIPG_STAFF_KEY", raising=False)
    if key is not None:
        monkeypatch.setenv("TIPG_STAFF_KEY", key)
    with pytest.raises(ValueError, match="TIPG_STAFF_KEY"):
        create_app()


@pytest.mark.asyncio
async def test_staff_auth_precedes_all_routes(monkeypatch):
    from cerulean_cloud.cloud_run_tipg.staff import create_app

    monkeypatch.setenv("TIPG_STAFF_KEY", "staff-test-key")
    monkeypatch.setenv("API_KEY", "pipeline-key")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as client:
        for path in (
            "/collections",
            "/collections/public.slick/items",
            "/collections/public.slick/tiles/WebMercatorQuad/0/0/0",
            "/llms.txt",
            "/guide",
            "/api",
            "/register",
        ):
            for header in (
                {},
                {"Authorization": "Bearer pipeline-key"},
                {"Authorization": "Basic staff-test-key"},
            ):
                response = await client.get(path, headers=header)
                assert response.status_code == 401
                assert response.headers["cache-control"] == "private, no-store"
        response = await client.get(
            "/llms.txt", headers={"Authorization": "Bearer staff-test-key"}
        )
        assert response.status_code == 200
        assert response.headers["cache-control"] == "private, no-store"


@pytest.mark.asyncio
async def test_staff_catalog_with_real_reader(postgresql, monkeypatch):
    """Serve actual migration-defined tables, exercising the same grants as deployment."""
    info = postgresql.info
    db = f"@{info.host}:{info.port}/{info.dbname}"
    monkeypatch.setenv("DB_URL", f"postgresql://{info.user}{db}")
    root = Path(__file__).resolve().parents[2]
    command.upgrade(Config(str(root / "alembic.ini")), "3c4693517ef6")
    with postgresql.cursor() as cur:
        cur.execute("""
            INSERT INTO trigger (id,trigger_logs,trigger_type) VALUES (1,'','test');
            INSERT INTO model (id,type,file_path,layers,cls_map,tile_width_m,tile_width_px,thresholds)
                VALUES (1,'test','','{}','{}',1024,256,'{}');
            INSERT INTO orchestrator_run (id,inference_start_time,inference_end_time,inference_run_logs,geometry,trigger,model)
                VALUES (1,now(),now(),'','POLYGON((0 0,1 0,1 1,0 0))',1,1);
            INSERT INTO slick (id,slick_timestamp,geometry,active,orchestrator_run,inference_idx,cls,notes)
                SELECT id,'2025-01-01','MULTIPOLYGON(((0 0,1 0,1 1,0 0)))',active,1,0,cls,'test note'
                FROM (VALUES (1,true,2),(2,false,2),(3,true,1)) AS s(id,active,cls);
            INSERT INTO aoi_type (id, table_name) VALUES (1,'test');
            INSERT INTO aoi (id,type,name,geometry)
                SELECT id,1,'test','MULTIPOLYGON(((0 0,1 0,1 1,0 0)))' FROM generate_series(1,2) AS id;
            INSERT INTO slick_to_aoi VALUES (1,1),(1,2);
            INSERT INTO source_type (id) SELECT generate_series(1,4);
            INSERT INTO source (id,type,ext_id) SELECT id,id,'test' FROM generate_series(1,4) AS id;
            INSERT INTO source_vessel (source_id) VALUES (1);
            INSERT INTO source_infra (source_id,geometry) VALUES (2,'POINT(0 0)');
            INSERT INTO source_dark (source_id,geometry) VALUES (3,'POINT(0 0)');
            INSERT INTO source_natural (source_id,geometry) VALUES (4,'POINT(0 0)');
        """)
    postgresql.commit()
    with closing(psycopg2.connect(info.dsn)) as admin:
        configure_reader(admin, "test-password")
        with admin, admin.cursor() as cur:
            cur.execute("GRANT SELECT (email) ON public.users TO PUBLIC")
        with pytest.raises(ValueError, match="users"):
            configure_reader(admin, "test-password")
        with admin, admin.cursor() as cur:
            cur.execute("REVOKE SELECT (email) ON public.users FROM PUBLIC")
        with admin, admin.cursor() as cur:
            cur.execute(f"GRANT SELECT ON public.users TO {READER}")
        configure_reader(admin, "test-password")
        with admin.cursor() as cur:
            for table in PRIVATE:
                cur.execute(
                    "SELECT has_any_column_privilege(%s,%s,'SELECT')",
                    (READER, f"public.{table}"),
                )
                assert cur.fetchone() == (False,), table
            for table in STAFF_TABLES:
                cur.execute(
                    "SELECT has_table_privilege(%s,%s,'INSERT, UPDATE, DELETE, TRUNCATE')",
                    (READER, f"public.{table}"),
                )
                assert cur.fetchone() == (False,), table

    monkeypatch.setenv("DATABASE_URL", f"postgresql://{READER}{db}")
    monkeypatch.setenv("PGPASSWORD", "test-password")
    monkeypatch.setenv("TIPG_STAFF_KEY", "staff-test-key")
    monkeypatch.setenv(
        "TIPG_DB_TABLES", json.dumps([f"public.{t}" for t in STAFF_TABLES])
    )
    monkeypatch.setenv("TIPG_DB_FUNCTIONS", "[]")
    monkeypatch.setenv("TIPG_DB_ONLY_SPATIAL_TABLES", "false")
    monkeypatch.setenv("TIPG_DB_SPATIAL_EXTENT", "false")
    monkeypatch.setenv("TIPG_DB_DATETIME_EXTENT", "false")
    monkeypatch.setenv("TIPG_TABLE_CONFIG__public_slick__GEOMCOL", "geometry")
    monkeypatch.setenv(
        "TIPG_TABLE_CONFIG__public_slick__DATETIMECOL", "slick_timestamp"
    )
    from cerulean_cloud.cloud_run_tipg import handler, staff

    handler = importlib.reload(handler)
    async with (
        handler.lifespan(handler.app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=staff.create_app()),
            base_url="http://test",
            headers={"Authorization": "Bearer staff-test-key"},
        ) as client,
    ):
        pool = handler.app.state.pool
        assert (await client.get("/register")).status_code == 200
        assert handler.app.state.pool is pool
        catalog = (await client.get("/collections?limit=100")).json()
        assert {c["id"] for c in catalog["collections"]} == {
            f"public.{t}" for t in STAFF_TABLES
        }
        for table in PRIVATE:
            assert (
                await client.get(f"/collections/public.{table}/items")
            ).status_code == 404
        path = "/collections/public.slick/items"
        features = (
            await client.get(
                path,
                params={
                    "bbox": "-1,-1,2,2",
                    "datetime": "2024-12-31T00:00:00Z/2025-01-02T00:00:00Z",
                },
            )
        ).json()["features"]
        assert {f["id"] for f in features} == {1, 2, 3}
        assert (await client.get(f"{path}/2")).json()["properties"]["active"] is False
        assert (await client.get(f"{path}/3")).json()["properties"][
            "notes"
        ] == "test note"
        links = (await client.get("/collections/public.slick_to_aoi/items")).json()[
            "features"
        ]
        assert {(f["properties"]["slick"], f["properties"]["aoi"]) for f in links} == {
            (1, 1),
            (1, 2),
        }
        for source_id, subtype in enumerate(
            ("vessel", "infra", "dark", "natural"), start=1
        ):
            response = await client.get(
                f"/collections/public.source_{subtype}/items/{source_id}"
            )
            assert response.json()["id"] == source_id
