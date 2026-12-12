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


@pytest.mark.asyncio
async def test_curated_collections(postgresql, monkeypatch):
    """Exercise the real migration and both API generations on one pooled connection."""
    info = postgresql.info
    url = f"postgresql://{info.user}@{info.host}:{info.port}/{info.dbname}"
    monkeypatch.setenv("DB_URL", url)
    monkeypatch.setattr(
        httpx,
        "get",
        lambda url: httpx.Response(
            200, json={"type": "FeatureCollection", "features": []}
        ),
    )
    config = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    command.upgrade(config, "ae31b7c92f04")
    with postgresql.cursor() as cur:
        cur.execute("""
            INSERT INTO trigger (trigger_logs, trigger_type) VALUES ('', 'test');
            INSERT INTO orchestrator_run (inference_start_time, inference_end_time,
                trigger, model, inference_run_logs, geometry, asa_vessel_time)
            SELECT now(), now(), (SELECT min(id) FROM trigger), min(id), '',
                   ST_MakeEnvelope(0,0,2,2,4326), '2025-05-05' FROM model;
            INSERT INTO slick (id, slick_timestamp, geometry, active, orchestrator_run,
                               inference_idx, cls, geometric_slick_potential)
            SELECT n, '2025-05-01', ST_Multi(geometry::geometry), n <> 6, r.id, 1, c.id,
                   CASE WHEN n=5 THEN 0.8 ELSE 0.9 END
            FROM generate_series(1,7) n JOIN cls c
              ON c.short_name = CASE WHEN n IN (1,4) THEN 'LAND' ELSE 'VESSEL' END
            CROSS JOIN orchestrator_run r;
            INSERT INTO users (email) VALUES ('review@example.org');
            INSERT INTO hitl_slick (id, slick, "user", cls, update_time)
            SELECT h.id, h.slick, u.id, c.id, '2025-05-03'
            FROM (VALUES (1,1,'SEA_ICE'), (2,1,'VESSEL'), (3,7,'ARTEFACT')) h(id,slick,code)
            JOIN cls c ON c.short_name=h.code JOIN users u ON u.email='review@example.org';
            INSERT INTO source (id, type, ext_id)
            SELECT v.id, t.id, v.ext_id FROM (VALUES (1,'VESSEL','001234567'),
                (2,'INFRA','p1'), (3,'DARK','D85'), (4,'VESSEL','rejected'),
                (5,'VESSEL','zero')) v(id,code,ext_id) JOIN source_type t ON t.short_name=v.code;
            INSERT INTO source_infra (source_id, geometry) VALUES (2, 'POINT(0 0)');
            INSERT INTO slick_to_source (id,slick,source,active,collated_score,
                                         hitl_verification,geometry,geojson_fc,create_time)
            SELECT v.*, 'POINT(0 0)', '{}', '2025-05-05'
            FROM (VALUES (11,1,1,true,0.4,NULL), (12,1,2,true,-1,true),
                         (13,1,3,true,0.3,NULL), (14,1,4,true,1,false),
                         (15,1,5,true,0,NULL), (16,2,1,true,0,NULL),
                         (17,3,1,false,1,NULL), (18,3,4,true,1,false)) v;
            CREATE VIEW api.check_access AS SELECT current_user::text AS id,
                current_setting('transaction_read_only') AS read_only,
                has_table_privilege('public.slick', 'SELECT') AS raw_access;
            GRANT SELECT ON api.check_access TO cerulean_api_reader;
        """)
    postgresql.commit()
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("DB_MAX_CONN_SIZE", "1")
    monkeypatch.setenv("TIPG_DB_SCHEMAS", '["public","api"]')
    monkeypatch.setenv("TIPG_DB_ONLY_SPATIAL_TABLES", "false")
    monkeypatch.setenv("TIPG_DB_SPATIAL_EXTENT", "false")
    monkeypatch.setenv("TIPG_DB_DATETIME_EXTENT", "false")
    monkeypatch.setenv("TIPG_SORT_COLUMNS", "false")
    items = {
        "curated_slicks": 1,
        "source_associations": 11,
        "source_catalog": "p1",
        "classification_catalog": "VESSEL",
        "source_type_catalog": "VESSEL",
    }
    monkeypatch.setenv(
        "TIPG_DB_TABLES",
        json.dumps([f"api.{k}" for k in items] + ["api.check_access", "public.cls"]),
    )
    from cerulean_cloud.cloud_run_tipg import handler

    handler = importlib.reload(handler)
    async with (
        handler.lifespan(handler.app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=handler.app),
            base_url="http://test/collections/",
        ) as client,
    ):
        result = await client.get("api.check_access/items")
        assert result.json()["features"][0]["properties"] == {
            "id": "cerulean_api_reader",
            "read_only": "on",
            "raw_access": False,
        }
        expected = json.loads(
            (
                Path(__file__).resolve().parents[2]
                / "docs/agent-skills/cerulean-investigation-maintenance/expected_contract.json"
            ).read_text()
        )
        for name, key in items.items():
            queryables = await client.get(f"api.{name}/queryables")
            assert (
                sorted(queryables.json()["properties"])
                == expected["queryables"][f"api.{name}"]
            )
            result = await client.get(f"api.{name}/items/{key}")
            assert result.json()["id"] == key
        result = await client.get("api.curated_slicks/items?bbox=0,0,1,1")
        slicks = result.json()["features"]
        assert [row["id"] for row in slicks] == [1, 3]
        props = slicks[0]["properties"]
        assert props["classification"] == "VESSEL"
        assert props["max_source_score"] == 0.4
        assert props["source_ids"] == {"VESSEL": ["001234567"], "INFRA": ["p1"]}
        assert (props["source_count"], props["verified_source_count"]) == (2, 1)
        assert (
            props["vessel_analyzed_at"] and props["infrastructure_analyzed_at"] is None
        )
        assert slicks[1]["properties"]["source_ids"] == {}
        path = "api.source_associations/items"
        result = await client.get(
            path, params={"datetime": "2025-05-01T00:00:00Z/2025-05-02T00:00:00Z"}
        )
        assert [f["id"] for f in result.json()["features"]] == [11, 12]
        result = await client.get(path + "?source_type=VESSEL&source_ext_id=001234567")
        assert result.json()["numberMatched"] == 1
        assert (
            await client.get(path + "?mmsi_or_structure_id=001234567")
        ).status_code == 422
        assert (await client.get("api_private.candidates/items")).status_code == 404
        assert (await client.get("public.cls/items")).status_code == 200
    postgresql.execute("DROP VIEW api.check_access")
    postgresql.commit()
    command.downgrade(config, "9c73b5c1d2e4")
