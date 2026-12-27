"""Public and staff TiPG collections must be explicitly allowlisted."""

import asyncio
import csv
import importlib
import json
from html import unescape
from pathlib import Path

import httpx
import psycopg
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
            CREATE TABLE slick_plus (id integer PRIMARY KEY, area double precision);
            INSERT INTO slick_plus VALUES (1, 1234.56789);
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
            legacy = await client.get("/collections/public.slick_plus/items?f=html")
            assert "1234.56789" in legacy.text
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


V2_SCHEMA = "5e1f7c90a2d4"
AREAS_OF = "SELECT array_agg(aoi ORDER BY aoi) FROM slick_to_aoi WHERE slick=%s"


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
    command.upgrade(config, "9c73b5c1d2e4")
    with postgresql.cursor() as cur:
        cur.execute("""
            INSERT INTO trigger (trigger_logs, trigger_type) VALUES ('', 'test');
            INSERT INTO sentinel1_grd (id, scene_id, start_time, end_time, url, geometry)
            SELECT n, 'SCENE-' || n, '2025-05-01', '2025-05-02', 'private',
                   ST_MakeEnvelope(0,0,2,2,4326) FROM generate_series(1,5) n;
            UPDATE sentinel1_grd SET geometry =
                'POLYGON((179 61,-179 61,-179 62,179 62,179 61))' WHERE id=5;
            INSERT INTO orchestrator_run (inference_start_time, inference_end_time,
                trigger, model, inference_run_logs, geometry, asa_vessel_time, sentinel1_grd, success)
            SELECT now(), now(), (SELECT min(id) FROM trigger), min(id), '',
                   ST_MakeEnvelope(0,0,2,2,4326), '2025-05-05', 1, true FROM model;
            INSERT INTO slick (id, slick_timestamp, create_time, geometry, active, orchestrator_run,
                               inference_idx, cls, geometric_slick_potential)
            SELECT n, '2025-05-01', '2025-05-02', ST_Multi(geometry::geometry), n <> 6, r.id, 1, c.id,
                   CASE WHEN n=5 THEN 0.8 ELSE 0.9 END
            FROM generate_series(1,7) n JOIN cls c
              ON c.short_name = CASE WHEN n IN (1,4) THEN 'LAND' ELSE 'VESSEL' END
            CROSS JOIN orchestrator_run r;
            INSERT INTO orchestrator_run (id, inference_start_time, inference_end_time,
                trigger, model, inference_run_logs, geometry, sentinel1_grd, success)
            SELECT v.id, '2025-05-06', '2025-05-07', r.trigger, r.model, 'private',
                   r.geometry, v.scene, v.success FROM orchestrator_run r
            CROSS JOIN (VALUES (11,2,false), (12,2,true), (13,3,true),
                               (14,3,false), (15,4,NULL)) v(id,scene,success);
            UPDATE slick SET area=1665666.163758397, fill_factor=0.11113207635783515 WHERE id=1;
            UPDATE slick SET geometry = ST_Multi(ST_MakeEnvelope(5,5,6,6,4326)) WHERE id=3;
            UPDATE orchestrator_run SET asa_infra_time = '1970-01-01' WHERE id=12;
            INSERT INTO users (email) VALUES ('review@example.org');
            INSERT INTO hitl_slick (id, slick, "user", cls, update_time)
            SELECT h.id, h.slick, u.id, c.id, '2025-05-03 17:20:44.245124'
            FROM (VALUES (1,1,'SEA_ICE'), (2,1,'VESSEL'), (3,7,'ARTEFACT')) h(id,slick,code)
            JOIN cls c ON c.short_name=h.code JOIN users u ON u.email='review@example.org';
            INSERT INTO tag(short_name,long_name,public,source_profile)
            VALUES ('exc','Exclude',true,false) ON CONFLICT DO NOTHING;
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
                         (17,3,1,false,1,NULL), (18,3,4,true,1,false),
                         (19,6,1,true,1,true)) v;
            UPDATE slick_to_source SET hitl_time='2025-05-08' WHERE id=14;
            INSERT INTO aoi (id, type, name, geometry)
            SELECT n, t.id, label, ST_Multi(ST_MakeEnvelope(0,0,6,6,4326))
            FROM (VALUES (101,'EEZ','French EEZ'), (102,'IHO','Mediterranean Sea'),
                         (103,'MPA','French reserve'), (104,'USER','Private'),
                         (105,'EEZ','Owned'), (106,'EEZ','Shared zone 205677')) v(n,code,label)
            JOIN aoi_type t ON t.short_name=code;
            INSERT INTO aoi_eez (aoi_id,mrgid,sovereigns) VALUES
                (101,5677,ARRAY['France']), (105,12,ARRAY['France']),
                (106,14,ARRAY['Monaco','France']);
            INSERT INTO aoi_iho (aoi_id,mrgid) VALUES (102,5677);
            INSERT INTO aoi_mpa (aoi_id,wdpaid) VALUES (103,765);
            INSERT INTO slick_to_aoi (slick,aoi) VALUES
                (1,101),(1,102),(1,104),(1,105),(3,102),(6,101);
            -- Before v2 a ring across the date line covered every longitude.
            INSERT INTO aoi_chunks (id, geometry) VALUES
                (103, ST_MakeEnvelope(10,60,20,63,4326)), (102, ST_MakeEnvelope(179,60,180,63,4326));
            INSERT INTO slick (id, slick_timestamp, create_time, geometry, active,
                               orchestrator_run, inference_idx, cls)
            SELECT 9, slick_timestamp, create_time,
                   'MULTIPOLYGON(((179.9 61,-179.9 61,-179.9 61.1,179.9 61.1,179.9 61)))',
                   false, 15, 1, cls FROM slick WHERE id=2;
        """)
    assert postgresql.execute(AREAS_OF, (9,)).fetchone() == ([102, 103],)
    postgresql.commit()
    command.upgrade(config, V2_SCHEMA)
    postgresql.execute("""
        CREATE VIEW api.check_access AS SELECT current_user::text AS id,
            current_setting('transaction_read_only') AS read_only,
            current_setting('statement_timeout') AS timeout;
    """)
    postgresql.commit()
    await check_exclusion_locks(postgresql, url)
    # A live edit before the backfill must survive the migration and rollback.
    postgresql.execute("UPDATE slick SET area=10 WHERE id=4")
    postgresql.commit()
    tracked = postgresql.execute(
        "SELECT updated_at FROM api_private.detection_version WHERE slick_id=4"
    ).fetchone()
    postgresql.commit()
    command.upgrade(config, "head")
    assert (
        postgresql.execute(
            "SELECT updated_at FROM api_private.detection_version WHERE slick_id=4"
        ).fetchone()
        == tracked
    )
    # Latest direct event, including a rejected source review (1), a creation
    # without reviews (5), an inactive detection (6) and a slick review (7).
    assert postgresql.execute("""
        SELECT slick_id, (updated_at AT TIME ZONE 'UTC')::date::text
        FROM api_private.detection_version WHERE slick_id NOT IN (4,9) ORDER BY slick_id
    """).fetchall() == [
        (1, "2025-05-08"),
        (2, "2025-05-05"),
        (3, "2025-05-05"),
        (5, "2025-05-02"),
        (6, "2025-05-05"),
        (7, "2025-05-03"),
    ]
    postgresql.execute("INSERT INTO aoi_user (aoi_id) VALUES (105)")
    postgresql.commit()
    check_reviewed_origins(postgresql)
    check_source_evidence(postgresql)
    check_date_line(postgresql)
    check_update_signals(postgresql)
    check_source_lookup_plan(postgresql)
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("DB_MAX_CONN_SIZE", "1")
    monkeypatch.setenv("TIPG_DB_SCHEMAS", '["public","api"]')
    monkeypatch.setenv("TIPG_DB_ONLY_SPATIAL_TABLES", "false")
    monkeypatch.setenv("TIPG_DB_SPATIAL_EXTENT", "false")
    monkeypatch.setenv("TIPG_DB_DATETIME_EXTENT", "false")
    monkeypatch.setenv("TIPG_SORT_COLUMNS", "false")
    items = {
        "area_catalog": "EEZ:5677",
        "area_type_catalog": "EEZ",
        "area_associations": "1:EEZ:5677",
        "curated_slicks": 1,
        "raw_detections": 6,
        "scene_inventory": 2,
        "source_associations": 11,
        "classification_catalog": "VESSEL",
        "source_type_catalog": "VESSEL",
    }
    monkeypatch.setenv(
        "TIPG_TABLE_CONFIG",
        json.dumps(
            {
                "api_scene_inventory": {
                    "pk": "id",
                    "geomcol": "geometry",
                    "datetimecol": "start_time",
                },
                "api_raw_detections": {
                    "pk": "id",
                    "geomcol": "geometry",
                    "datetimecol": "slick_timestamp",
                },
            }
        ),
    )
    tables = [f"api.{k}" for k in items] + ["api.check_access", "public.cls"]
    tables += ["public.slick_plus", "public.source_plus"]
    monkeypatch.setenv("TIPG_DB_TABLES", json.dumps(tables))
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
            "id": info.user,
            "read_only": "on",
            "timeout": "10s",
        }
        # The same connection must be ready for v1 after the v2 request.
        async with handler.app.state.pool.acquire() as conn:
            assert await conn.fetchval("SHOW transaction_read_only") == "off"
            assert await conn.fetchval("SHOW statement_timeout") == "0"
        assert (await client.get("public.slick/items")).status_code == 404
        expected = json.loads(
            (
                Path(__file__).resolve().parents[2]
                / "docs/agent-skills/cerulean-investigation-maintenance/expected_contract.json"
            ).read_text()
        )
        # The legacy tables include public and private links on slick 1. None
        # should be inferred from v1 before shared datasets are published.
        for collection in ("area_type_catalog", "area_catalog", "area_associations"):
            response = await client.get(f"api.{collection}/items?count=exact")
            assert response.json()["numberMatched"] == 0
        slick = (await client.get("api.curated_slicks/items/1")).json()
        assert slick["properties"]["area_ids"] is None
        for path in (
            "curated_slicks/items?area_id=101",
            "curated_slicks/items?area_id=MPA:2628",
            "area_associations/items?area_id=MPA:2628",
            "area_catalog/items?area_type=EEZ",
        ):
            unavailable = await client.get(f"api.{path}")
            assert unavailable.status_code == 422
            assert "area_type_catalog" in unavailable.json()["detail"]
        publish_test_areas(postgresql)
        for name, key in items.items():
            queryables = await client.get(f"api.{name}/queryables")
            assert (
                sorted(queryables.json()["properties"])
                == expected["queryables"][f"api.{name}"]
            )
            result = await client.get(f"api.{name}/items/{key}")
            assert result.json()["id"] == key
        await check_areas(client)
        await check_curated_sources(client)
        # A new boundary removes slick 3 from the site, but keeps the saved ID.
        postgresql.execute("UPDATE api_private.test_types SET version='2'")
        postgresql.execute("DELETE FROM api_private.test_links WHERE slick_id=3")
        postgresql.commit()
        matches = await client.get("api.curated_slicks/items?area_id=MPA:2628")
        assert [f["id"] for f in matches.json()["features"]] == [1]
        site = await client.get("api.area_associations/items/1:MPA:2628")
        assert site.json()["properties"]["area_version"] == "2"
        assert (
            await client.get("api.area_associations/items/3:MPA:2628")
        ).status_code == 404
        slick = await client.get("api.curated_slicks/items/3")
        assert slick.json()["properties"]["area_ids"] == {
            "EEZ": [],
            "IHO": [],
            "MPA": [],
        }
        postgresql.execute("DELETE FROM api_private.test_types WHERE code='EEZ'")
        postgresql.commit()
        assert (await client.get("api.area_catalog/items/EEZ:5677")).status_code == 404
        assert not (await client.get("api.area_catalog/items?q=france")).json()[
            "features"
        ]
        assert (
            await client.get("api.area_associations/items/1:EEZ:5677")
        ).status_code == 404
        mixed = await client.get("api.curated_slicks/items?area_id=MPA:2628,EEZ:5677")
        assert mixed.status_code == 422
        assert "EEZ:5677" in mixed.json()["detail"]
        await check_pagination(client, handler, monkeypatch)
        await check_polygon_search(client)
        await check_query_errors(client, handler, monkeypatch)
        await check_classification_filters(client)
        result = await client.get("api.curated_slicks/items?bbox=0,0,6,6")
        slicks = result.json()["features"]
        assert [row["id"] for row in slicks] == [1, 3]
        props = slicks[0]["properties"]
        assert props["slick_timestamp"].endswith(("+00:00", "Z"))
        assert props["reviewed_at"].endswith(("+00:00", "Z"))
        detail = await client.get("api.source_associations/items/11")
        pair = detail.json()["properties"]
        assert (
            pair["source_url"]
            == "https://cerulean.skytruth.org/sources/vessel/001234567"
        )
        assert pair["slick_classification"] == "VESSEL"
        assert props["slick_url"] == "https://cerulean.skytruth.org/slicks/1"
        assert props["area_ids"] == {"IHO": ["IHO:5677"], "MPA": ["MPA:2628"]}
        assert props["geometric_slick_potential"] == 0.9
        assert props["classification"] == "VESSEL"
        assert props["max_source_score"] == 0.4
        assert props["source_ids"] == {
            "VESSEL": ["001234567"],
            "INFRA": ["p1"],
            "DARK": ["D85"],
        }
        assert (props["source_count"], props["verified_source_count"]) == (3, 1)
        assert slicks[1]["properties"]["source_ids"] == {}
        assert slicks[1]["properties"]["source_count"] == 0
        assert slicks[1]["properties"]["verified_source_count"] is None
        for predicate, expected_id in [
            ("classification IS NULL", 3),
            ("classification IS NOT NULL AND id > 0", 1),
        ]:
            result = await client.get(
                "api.curated_slicks/items", params={"filter": predicate}
            )
            assert [f["id"] for f in result.json()["features"]] == [expected_id]
        window = "2025-05-01T00:00:00Z/2025-05-02T00:00:00Z"
        result = await client.get(
            "api.raw_detections/items",
            params={"datetime": window, "bbox": "0,0,6,6", "sortby": "id"},
        )
        raw = [f["properties"] for f in result.json()["features"]]
        assert [p["curation_exclusion_reason"] for p in raw] == [
            None,
            "low_source_score",
            None,
            "land_mask",
            "low_geometric_slick_potential",
            "inactive",
            "reviewed_not_oil",
        ]
        assert [p["id"] for p in raw if p["is_curated"]] == [1, 3]
        assert raw[0]["classification"] == "VESSEL"
        assert raw[0]["source_ids"] == props["source_ids"]
        assert raw[5]["source_ids"] is None and raw[5]["source_count"] is None
        assert raw[5]["updated_at"].startswith("2025-05-05T00:00:00")
        assert raw[5]["verified_source_count"] is None
        assert raw[2]["verified_source_count"] is None
        assert raw[0]["updated_at"] == props["updated_at"] == pair["updated_at"]
        assert not raw[5]["active"]
        result = await client.get("api.raw_detections/items?is_curated=true")
        assert {f["id"] for f in result.json()["features"]} == {1, 3}
        result = await client.get(
            "api.raw_detections/items?active=true&is_curated=false"
        )
        assert {f["id"] for f in result.json()["features"]} == {2, 4, 5, 7}
        result = await client.get(
            "api.scene_inventory/items",
            params={"datetime": window, "sortby": "id"},
        )
        scenes = [f["properties"] for f in result.json()["features"]]
        assert [s["raw_detection_count"] for s in scenes] == [7, 0, None, None, None]
        assert [s["curated_slick_count"] for s in scenes] == [2, 0, None, None, None]
        assert scenes[2]["processed_at"] is not None
        assert scenes[3]["processed_at"] is None
        page = await client.get("api.scene_inventory/items?limit=2")
        assert httpx.URL(page.links["next"]["url"]).params["cursor"] == "2"
        following = await client.get(page.links["next"]["url"])
        assert [f["id"] for f in following.json()["features"]] == [3, 4]
        for box, count in [
            ("-1,61,1,62", 0),
            ("179.2,61,179.8,62", 1),
            ("-179.8,61,-179.2,62", 1),
        ]:
            response = await client.get(
                "api.scene_inventory/items", params={"bbox": box, "count": "exact"}
            )
            assert response.json()["numberMatched"] == count, box
        assert scenes[0]["start_time"].endswith(("+00:00", "Z"))
        assert scenes[1]["updated_at"] is not None
        assert scenes[4]["updated_at"] is None
        scoped = "api.curated_slicks/items?bbox=0,0,1,1&properties=id"
        result = await client.get(scoped + "&bbox-only=true&count=exact")
        assert result.json()["numberMatched"] == 1
        assert (await client.get(scoped + "&geom-column=none")).status_code == 422
        result = await client.get("api.scene_inventory/items?raw_detection_count=0")
        assert [f["id"] for f in result.json()["features"]] == [2]
        assert (
            await client.get("api_private.detection_version/items")
        ).status_code == 404
        path = "api.source_associations/items"
        result = await client.get(
            path, params={"datetime": "2025-05-01T00:00:00Z/2025-05-02T00:00:00Z"}
        )
        assert [f["id"] for f in result.json()["features"]] == [11, 12, 13]
        infra = result.json()["features"][1]["properties"]
        assert "/sources/infra/p1?structure_id=p1&" in infra["source_url"]
        dark = (await client.get(path + "?source_type=DARK")).json()["features"]
        assert [f["id"] for f in dark] == [13]
        assert dark[0]["properties"]["source_ext_id"] == "D85"
        assert dark[0]["properties"]["source_url"] is None
        assert dark[0]["properties"]["source_score"] == 0.3
        dark_type = (await client.get("api.source_type_catalog/items/DARK")).json()[
            "properties"
        ]
        assert dark_type["ext_id_name"] == "dark_id"
        assert dark_type["provider"] == "Global Fishing Watch"
        assert dark_type["source_url"].startswith("https://globalfishingwatch.org/")
        assert "Sentinel-1" in dark_type["citation"]
        paired = await client.get(path + "?source_type=DARK&source_ext_id=D85")
        assert paired.json()["features"] == dark
        result = await client.get(path + "?source_type=VESSEL&source_ext_id=001234567")
        assert result.json()["numberReturned"] == 1
        legacy = await client.get(path + "?mmsi_or_structure_id=001234567")
        assert legacy.status_code == 422 and "source_ext_id" in legacy.json()["detail"]
        assert (await client.get("api_private.candidates/items")).status_code == 404
        assert (await client.get("public.cls/items")).status_code == 200
        # Exercise the maintenance script against this small, non-Sicilian
        # fixture without sending requests outside the in-process TiPG app.
        monkeypatch.syspath_prepend(
            Path(__file__).resolve().parents[2]
            / "docs/agent-skills/cerulean-investigation-maintenance"
        )
        import check_contract

        loop = asyncio.get_running_loop()

        def local_send(url, body=None):
            path = url.partition("/collections")[2]
            method = "GET" if body is None else "POST"
            response = asyncio.run_coroutine_threadsafe(
                client.request(method, "http://test/collections" + path, json=body),
                loop,
            ).result(timeout=15)
            following = response.links.get("next", {}).get("url")
            return response.status_code, response.json(), following

        monkeypatch.setattr(check_contract, "send", local_send)
        # Force several pages on the tiny sample.
        monkeypatch.setattr(check_contract, "PAGE", 1)
        monkeypatch.setitem(check_contract.EXPECTED, "collections", sorted(tables))
        await asyncio.to_thread(check_contract.main, "test")
        postgresql.execute("UPDATE slick SET active=false WHERE id=1")
        postgresql.commit()
        result = await client.get("api.curated_slicks/items?ids=1")
        assert result.headers["cache-control"] == "no-cache"
        assert result.json()["numberReturned"] == 0
        result = await client.get("api.raw_detections/items/1")
        assert result.headers["cache-control"] == "no-cache"
        hidden = result.json()["properties"]
        assert (
            hidden["curation_exclusion_reason"] == "inactive"
            and hidden["source_ids"] is None
        )
        assert hidden["updated_at"]
        assert (await client.get(path + "?slick_id=1")).json()["numberReturned"] == 0
        assert (await client.get("api.source_catalog/items")).status_code == 404
        await check_refresh(client, postgresql)
    postgresql.execute("""
        UPDATE slick_to_source SET active=false WHERE id=16;
        UPDATE hitl_slick SET slick=2 WHERE id=3;
        DELETE FROM hitl_slick WHERE id=3;
    """)
    assert postgresql.execute("""
        SELECT id, is_curated FROM api.raw_detections WHERE id IN (2,7) ORDER BY id
    """).fetchall() == [(2, True), (7, True)]
    # Fresh writes and related changes are tracked without rewriting historical rows.
    postgresql.execute("""
        INSERT INTO slick (id, slick_timestamp, geometry, active, orchestrator_run, inference_idx, cls)
        SELECT 8, slick_timestamp, geometry, true, 12, inference_idx, cls FROM slick WHERE id=3;
        INSERT INTO slick_to_source (id,slick,source,active,collated_score,geometry,geojson_fc)
        VALUES (20,8,1,true,0.3,'POINT(0 0)','{}');
        UPDATE source SET ext_id='001234568' WHERE id=1;
        UPDATE sentinel1_grd SET scene_id='renamed' WHERE id=2;
        UPDATE orchestrator_run SET asa_vessel_time=now(), asa_infra_time=now() WHERE id=12;
        SET CONSTRAINTS ALL IMMEDIATE;
    """)
    assert postgresql.execute("""
        SELECT updated_at > now(), scene_id, source_ids FROM api.raw_detections WHERE id=8
    """).fetchone() == (True, "renamed", {"VESSEL": ["001234568"]})
    assert postgresql.execute("""
        SELECT raw_detection_count, curated_slick_count FROM api.scene_inventory WHERE id=2
    """).fetchone() == (1, 1)
    # Test the automatic masks independently of other human-only exclusions.
    for code, reason in [
        ("SEA_ICE", "sea_ice_mask"),
        ("LAND", "land_mask"),
        ("ARTEFACT", None),
        ("NOT_OIL", None),
    ]:
        postgresql.execute(
            "UPDATE slick SET cls=(SELECT id FROM cls WHERE short_name=%s) WHERE id=8",
            (code,),
        )
        assert postgresql.execute(
            "SELECT curation_exclusion_reason FROM api.raw_detections WHERE id=8"
        ).fetchone() == (reason,)
    postgresql.execute(
        "UPDATE slick_to_source SET source=3, hitl_verification=true WHERE id=20"
    )
    # A verified match alone does not establish a slick review.
    assert postgresql.execute(
        "SELECT source_count, verified_source_count, source_ids FROM api.curated_slicks WHERE id=8"
    ).fetchone() == (1, None, {"DARK": ["D85"]})
    postgresql.execute("DELETE FROM slick_to_source WHERE id=20")
    assert postgresql.execute(
        "SELECT curation_exclusion_reason FROM api.raw_detections WHERE id=8"
    ).fetchone() == ("missing_geometric_slick_potential",)
    postgresql.rollback()
    await check_first_match_commit(postgresql)
    postgresql.execute("DROP VIEW api.check_access")
    postgresql.commit()
    command.downgrade(config, V2_SCHEMA)
    assert (
        postgresql.execute(
            "SELECT updated_at FROM api_private.detection_version WHERE slick_id=4"
        ).fetchone()
        == tracked
    )
    postgresql.commit()
    command.downgrade(config, "9c73b5c1d2e4")
    assert postgresql.execute(
        "SELECT to_regnamespace('api'), to_regnamespace('api_private')"
    ).fetchone() == (None, None)


def check_source_evidence(db):
    """A verified source keeps its slick. A seep is no evidence either way."""
    exclusion = "SELECT curation_exclusion_reason FROM api.raw_detections WHERE id=2"
    assert db.execute(exclusion).fetchone() == ("low_source_score",)
    db.execute("""
        INSERT INTO source (id,type,ext_id) SELECT 6,id,'seep' FROM source_type
        WHERE short_name='NATURAL';
        INSERT INTO slick_to_source (id,slick,source,active,collated_score,geometry,geojson_fc)
        VALUES (30,2,6,true,1,'POINT(0 0)','{}'), (31,3,6,true,-1,'POINT(0 0)','{}');
    """)
    # The seep neither qualifies slick 2 nor blocks slick 3.
    assert db.execute(exclusion).fetchone() == ("low_source_score",)
    db.execute("UPDATE slick_to_source SET hitl_verification=true WHERE id=30")
    assert db.execute(exclusion).fetchone() == ("low_source_score",)
    assert db.execute(
        "SELECT max_source_score FROM api.curated_slicks WHERE id=3"
    ).fetchone() == (None,)
    db.execute(
        "UPDATE slick_to_source SET source=3, collated_score=-0.6, hitl_verification=true WHERE id=16"
    )
    db.execute("SET CONSTRAINTS ALL IMMEDIATE")
    assert db.execute("""
        SELECT max_source_score, source_ids FROM api.curated_slicks WHERE id=2
    """).fetchone() == (-0.6, {"DARK": ["D85"], "NATURAL": ["seep"]})
    # A review of the slick outranks a verified match.
    db.execute("""
        INSERT INTO hitl_slick (id,slick,"user",cls,update_time)
        SELECT 20,2,"user",(SELECT id FROM cls WHERE short_name='NOT_OIL'),now()
        FROM hitl_slick WHERE id=2
    """)
    assert db.execute(exclusion).fetchone() == ("reviewed_not_oil",)
    db.rollback()


def check_date_line(db):
    shape = """SELECT ST_NumGeometries(geometry::geometry),
        ST_Intersects(geometry::geometry, ST_MakeEnvelope(10,60,20,63,4326))
        FROM slick WHERE id=%s"""
    db.execute("""
        INSERT INTO slick (id, slick_timestamp, geometry, active, orchestrator_run, inference_idx, cls)
        SELECT 10, slick_timestamp,
               'MULTIPOLYGON(((179.9 61,-179.9 61,-179.9 61.1,179.9 61.1,179.9 61)))',
               true, 12, 1, cls FROM slick WHERE id=3
    """)
    # The migration repaired slick 9. The trigger splits slick 10 as it arrives.
    for slick in (9, 10):
        assert db.execute(shape, (slick,)).fetchone() == (2, False)
        assert db.execute(AREAS_OF, (slick,)).fetchone() == ([102],)
    db.rollback()


def publish_test_areas(db):
    """Exercise the three inputs the shared-datasets migration will replace."""
    db.execute("""
        CREATE TABLE api_private.test_types (code text, version text DEFAULT '1');
        INSERT INTO api_private.test_types (code) VALUES ('EEZ'), ('IHO'), ('MPA');
        CREATE OR REPLACE VIEW api.area_type_catalog AS
        SELECT code AS id, code AS name, 'Credit'::text AS citation, NULL::text AS source_url,
               version AS area_version,
               ARRAY[CASE WHEN code='MPA' THEN 'SITE_ID' ELSE 'MRGID' END] AS identifier_names,
               'intersection'::text AS match_method, 0::float8 AS buffer_m
        FROM api_private.test_types;
        CREATE OR REPLACE VIEW api_private.areas AS
        SELECT code || ':' || key AS id, label AS name, code AS area_type,
               jsonb_build_object(CASE WHEN code='MPA' THEN 'SITE_ID' ELSE 'MRGID' END, key) AS identifiers,
               NULL::text AS area_url, aliases AS search_names
        FROM (VALUES
            ('EEZ','5677','French EEZ',ARRAY['France']),
            ('IHO','5677','Mediterranean Sea',NULL),
            ('EEZ','14','Shared zone 205677',ARRAY['Monaco','France']),
            ('MPA','2628','Great Barrier Reef',ARRAY['Reef parcel']),
            ('MPA','007','French reserve',NULL)
        ) t(code,key,label,aliases);
        -- Slick 1 touches two reef parcels. Slick 3 touches only a third.
        CREATE TABLE api_private.test_links (slick_id bigint, area_id text);
        INSERT INTO api_private.test_links VALUES
            (1,'EEZ:5677'), (1,'IHO:5677'), (3,'IHO:5677'), (6,'EEZ:5677'),
            (1,'MPA:2628'), (1,'MPA:2628'), (3,'MPA:2628');
        CREATE OR REPLACE VIEW api_private.area_links AS SELECT * FROM api_private.test_links;
    """)
    db.commit()


def check_update_signals(db):
    """Only a public change moves updated_at, and deleting a slick needs no order."""

    def touched(statement):
        before = db.execute("SELECT clock_timestamp()").fetchone()[0]
        with db.transaction():
            db.execute("SET CONSTRAINTS ALL DEFERRED")
            db.execute(statement)
            db.execute("SET CONSTRAINTS ALL IMMEDIATE")
        return [
            row[0]
            for row in db.execute(
                "SELECT slick_id FROM api_private.detection_version "
                "WHERE updated_at > %s ORDER BY 1",
                (before,),
            )
        ]

    state = "SELECT vessel_analysis FROM api.raw_detections WHERE id=9"
    assert db.execute(state).fetchone() == ("not_recorded",)
    stamp = "UPDATE orchestrator_run SET {}=now() WHERE id=15"
    assert touched(stamp.format("asa_vessel_time")) == [9]
    assert db.execute(state).fetchone() == ("complete",)
    assert touched(stamp.format("asa_vessel_time")) == []
    assert touched(stamp.format("asa_infra_time")) == []
    assert touched("UPDATE slick SET aspect_ratio_factor=0.35 WHERE id=9") == [9]
    assert db.execute(state).fetchone() == ("skipped",)
    assert touched("UPDATE slick SET centerlines='{}' WHERE id=9") == []
    assert (
        touched(
            "DELETE FROM slick_to_source WHERE slick=3; DELETE FROM slick WHERE id=3"
        )
        == []
    )
    assert not db.execute(
        "SELECT 1 FROM api_private.detection_version WHERE slick_id=3"
    ).fetchone()
    db.rollback()


def check_source_lookup_plan(db):
    # Prefer a parameterized lookup even on the tiny fixture. A top-level
    # recursive CTE in screened_detections prevents this join from reaching
    # slick's primary key and instead screens the whole detection history.
    db.execute("""
        SET LOCAL from_collapse_limit=20;
        SET LOCAL join_collapse_limit=20;
        SET LOCAL enable_seqscan=off;
        SET LOCAL enable_hashjoin=off;
        SET LOCAL enable_mergejoin=off
    """)
    plan = db.execute("""
        EXPLAIN (FORMAT JSON) SELECT id FROM api.source_associations
        WHERE source_type='VESSEL' AND source_ext_id='123456789'
    """).fetchone()[0][0]["Plan"]

    def lookups(node):
        if node.get("Relation Name") == "slick":
            yield node.get("Index Cond", "")
        for child in node.get("Plans", []):
            yield from lookups(child)

    assert any("id =" in condition for condition in lookups(plan)), plan
    db.rollback()


def check_reviewed_origins(db):
    # One new review per slick. The first replaces a prior VESSEL decision.
    db.execute("""
        UPDATE slick_to_source SET collated_score=-0.723 WHERE id=16;
        UPDATE slick SET geometric_slick_potential=NULL WHERE id=5;
        INSERT INTO hitl_slick (id, slick, "user", cls, update_time)
        SELECT 10 + r.slick, r.slick, u.id, c.id, '2025-05-09'
        FROM (VALUES (1,'NATURAL'), (2,'ANTHRO'), (5,'COIN_VESSEL'), (6,'INFRA')) r(slick,code)
        JOIN cls c ON c.short_name=r.code JOIN users u ON u.email='review@example.org';
        SET CONSTRAINTS ALL IMMEDIATE;
    """)
    assert db.execute("""
        SELECT id, curation_exclusion_reason, source_count, verified_source_count
        FROM api.raw_detections WHERE id IN (1,2,5,6) ORDER BY id
    """).fetchall() == [
        (1, "reviewed_natural", None, None),
        (2, None, 0, 0),
        (5, None, 0, 0),
        (6, "inactive", None, None),
    ]
    assert db.execute("""
        SELECT id, max_source_score, source_ids FROM api.curated_slicks ORDER BY id
    """).fetchall() == [(2, -0.723, {}), (3, None, {}), (5, None, {})]
    assert db.execute("SELECT slick_id FROM api.source_associations").fetchall() == []
    assert not db.execute(
        "SELECT 1 FROM api.area_associations WHERE slick_id=1"
    ).fetchone()
    assert db.execute("""
        SELECT curated_slick_count FROM api.scene_inventory WHERE id=1
    """).fetchone() == (3,)
    # Ambiguous reviews still require evidence. Automatic origin guesses do not decide.
    db.execute("""
        UPDATE hitl_slick SET cls=(SELECT id FROM cls WHERE short_name='AMBIGUOUS') WHERE id=12;
        UPDATE slick SET cls=(SELECT id FROM cls WHERE short_name='NATURAL') WHERE id=3;
    """)
    assert db.execute("""
        SELECT id, curation_exclusion_reason FROM api.raw_detections WHERE id IN (2,3) ORDER BY id
    """).fetchall() == [(2, "low_source_score"), (3, None)]
    db.rollback()


_EXCLUDE_SOURCE = """
    INSERT INTO source_to_tag(source_ext_id,source_type,tag)
    SELECT s.ext_id,s.type,t.id FROM source s,tag t WHERE s.id=2 AND t.short_name='exc'
"""
_UPSERT_MATCH = """
    INSERT INTO slick_to_source (id,slick,source,active,collated_score,geometry,geojson_fc)
    VALUES (81,2,2,true,0,'POINT(0 0)','{}')
    ON CONFLICT (slick,source) DO UPDATE SET active=true, rank=1
"""


async def check_exclusion_locks(editor, url):
    from cerulean_cloud.database_client import DatabaseClient, get_engine

    # ASA holds the slick while it reranks. An exclusion and the first review
    # must both be free to finish, or either could deadlock with ASA.
    with editor.transaction(force_rollback=True):
        editor.execute("SET LOCAL lock_timeout='200ms'")
        engine = get_engine(url.replace("postgresql:", "postgresql+asyncpg:"))
        try:
            async with DatabaseClient(engine) as asa, asa.session.begin():
                await asa.lock_slick(1)
                editor.execute("UPDATE hitl_slick SET confidence=confidence WHERE id=2")
                editor.execute("UPDATE hitl_slick SET update_time=now() WHERE id=2")
                editor.execute(_EXCLUDE_SOURCE)
                editor.execute("SET CONSTRAINTS ALL IMMEDIATE")
        finally:
            await engine.dispose()
        assert editor.execute(
            "SELECT active FROM slick_to_source WHERE id=12"
        ).fetchone() == (False,)
        # Slick 2 has no association to this source yet. Its first insert
        # must wait for the tag even though there was no match to lock.
        with psycopg.connect(editor.info.dsn) as writer:
            writer.execute("SET LOCAL lock_timeout='200ms'")
            with pytest.raises(psycopg.errors.LockNotAvailable), writer.transaction():
                writer.execute(_UPSERT_MATCH)


async def check_first_match_commit(editor):
    """A match committed while EXC waits must be locked before it is changed."""
    pid = editor.info.backend_pid
    with (
        editor.transaction(force_rollback=True),
        psycopg.connect(editor.info.dsn) as first,
        psycopg.connect(editor.info.dsn) as asa,
    ):
        editor.execute("SET LOCAL statement_timeout='5s'")
        first.execute(_UPSERT_MATCH)
        asa.execute("UPDATE slick_to_source SET active=true, rank=1 WHERE id=12")
        asa.execute("SET LOCAL lock_timeout='1s'")
        edit = asyncio.create_task(asyncio.to_thread(editor.execute, _EXCLUDE_SOURCE))

        async def wait_for_blocker(conn):
            async with asyncio.timeout(2):
                while (
                    conn.info.backend_pid
                    not in conn.execute(
                        "SELECT pg_blocking_pids(%s)", (pid,)
                    ).fetchone()[0]
                ):
                    assert not edit.done(), (
                        "EXC updated a match without waiting for its writer"
                    )
                    await asyncio.sleep(0.01)

        try:
            await wait_for_blocker(first)
            first.commit()
            await wait_for_blocker(asa)
            asa.execute(
                _UPSERT_MATCH
            )  # Existing pairs must not wait on the EXC source lock.
            asa.commit()
        finally:
            first.rollback()
            asa.rollback()
            await edit
        assert editor.execute(
            "SELECT active FROM slick_to_source WHERE id IN (12,81)"
        ).fetchall() == [(False,), (False,)]


async def check_polygon_search(client):
    path = "api.curated_slicks/search"
    preflight = await client.options(
        path,
        headers={
            "origin": "https://skytruth.github.io",
            "access-control-request-method": "POST",
            "access-control-request-headers": "content-type",
        },
    )
    assert preflight.status_code == 200
    triangle = [[0, 0], [6, 0], [0, 6], [0, 0]]
    shape = {"type": "Polygon", "coordinates": [triangle]}
    body = {
        "intersects": shape,
        "datetime": "2025-05-01T00:00:00Z/2025-05-02T00:00:00Z",
        "limit": 1,
    }
    # The box includes slick 3, but the triangle does not.
    expected = await client.get(
        "api.curated_slicks/items",
        params={
            "filter": "S_INTERSECTS(geometry,POLYGON((0 0,6 0,0 6,0 0)))",
        },
    )
    page = (await client.post(path + "?count=exact", json=body)).json()
    assert page["numberMatched"] == page["numberReturned"] == 1
    assert page["features"][0]["id"] == 1
    assert page["features"][0]["geometry"] == expected.json()["features"][0]["geometry"]
    hole = [[-1, -1], [3, -1], [3, 3], [-1, 3], [-1, -1]]
    outer = [[-2, -2], [7, -2], [7, 7], [-2, 7], [-2, -2]]
    ring = {"type": "Polygon", "coordinates": [outer, hole]}
    result = await client.post(path, json={"intersects": ring})
    assert [feature["id"] for feature in result.json()["features"]] == [3]
    empty = await client.post(
        path,
        json={**body, "datetime": "2024-01-01T00:00:00Z"},
        headers={"Accept": "text/csv"},
    )
    assert empty.status_code == 200
    assert empty.headers["content-type"] == "application/geo+json"
    assert empty.json()["type"] == "FeatureCollection"
    assert empty.json()["features"] == []
    interval = await client.post(path, json={**body, "datetime": "a/b/c"})
    assert interval.status_code == 422 and "start/end" in interval.json()["detail"]

    wide = [[-100, 0], [100, 0], [100, 10], [-100, 10], [-100, 0]]
    area = {"intersects": {"type": "Polygon", "coordinates": [wide]}}
    result = await client.post(path, json=area)
    assert result.status_code == 422 and "180°" in result.json()["detail"]
    wide.insert(3, [0, 10])
    wide.insert(1, [0, 0])
    assert (await client.post(path, json=area)).status_code == 200

    # An outline at the position limit must stay in the POST body on subsequent pages.
    edge = [[i / 10000, 0] for i in range(50_000 - 4)]
    body["intersects"] = {
        "type": "MultiPolygon",
        "coordinates": [[[*edge, [6, 0], [6, 6], [0, 6], [0, 0]]]],
    }
    for query, token in [("", "cursor"), ("&count=exact", "offset")]:
        first = await client.post(path + "?utm_source=test" + query, json=body)
        assert len(first.request.content) > 65536
        assert first.json()["features"][0]["id"] == 1
        (link,) = first.json()["links"]
        assert link["method"] == "POST" and link["href"] == first.links["next"]["url"]
        assert link["href"].endswith(f"/search?utm_source=test{query}&{token}=1")
        last = (await client.post(link["href"], json=body)).json()
        assert last["features"][0]["id"] == 3 and not last["links"]

    for coords in [
        [],
        [*triangle[:-1], [1, 1]],
        [[0, 0], [2, 2], [0, 2], [2, 0], [0, 0]],
        [[0, 0], [181, 0], [0, 1], [0, 0]],
        [[179, 0], [-179, 0], [179, 1], [179, 0]],
    ]:
        bad = {"type": "Polygon", "coordinates": [coords]}
        assert (await client.post(path, json={"intersects": bad})).status_code == 422
    small = {"intersects": ring}
    for bad in [{}, {**small, "bbox": [0, 0, 6, 6]}, {**small, "limit": 0}]:
        assert (await client.post(path, json=bad)).status_code == 422
    assert (await client.post(path + "?bbox=0,0,1,1", json=small)).status_code == 422
    assert (await client.post("public.cls/search", json=small)).status_code == 404
    assert (await client.post("api.area_catalog/search", json=small)).status_code == 422
    # Count across parts before validating individual points or ring closure.
    huge = {
        "type": "MultiPolygon",
        "coordinates": [[triangle * 6250], [triangle * 6250 + [[1, 1]]]],
    }
    assert (await client.post(path, json={"intersects": huge})).status_code == 413

    async def chunks(chunk):
        yield chunk
        yield chunk
        pytest.fail("Read the rest of an oversized search before rejecting it")

    for chunk in (b" " * 2_500_001, b"[0,0]," * 40_000):
        response = await client.post(
            path, content=chunks(chunk), headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 413


async def check_classification_filters(client):
    # Slick 1 has a VESSEL review overriding LAND. Slick 3 is automatically
    # VESSEL but unreviewed, so only the first belongs in a human search.
    path = "api.curated_slicks/items"
    result = await client.get(path + "?classification=anthro&count=exact")
    assert result.json()["numberMatched"] == 1
    (slick,) = result.json()["features"]
    assert slick["id"] == 1 and slick["properties"]["classification"] == "VESSEL"
    exact = await client.get(path, params={"filter": "classification = 'ANTHRO'"})
    assert exact.json()["features"] == []
    assert (await client.get(path + "?classification=ANTHRO&cursor=1")).json()[
        "features"
    ] == []
    raw = await client.get("api.raw_detections/items?classification=anthro")
    assert [row["id"] for row in raw.json()["features"]] == [1]
    pairs = await client.get(
        "api.source_associations/items?slick_classification=ANTHRO&source_type=INFRA"
    )
    assert [row["id"] for row in pairs.json()["features"]] == [12]

    catalog = "api.classification_catalog/items"
    result = await client.get(catalog + "?classification=Anthro")
    assert {row["id"] for row in result.json()["features"]} == {
        "ANTHRO",
        "INFRA",
        "VESSEL",
        "OLD_VESSEL",
        "REC_VESSEL",
        "COIN_VESSEL",
    }
    result = await client.get(catalog + "?classification=rec_vessel,NATURAL&sortby=id")
    assert [row["id"] for row in result.json()["features"]] == [
        "COIN_VESSEL",
        "NATURAL",
        "REC_VESSEL",
    ]
    for value in ("ANTHRO,typo", "ANTHRO,", "typo"):
        assert (
            await client.get(path, params={"classification": value})
        ).status_code == 422


async def check_query_errors(client, handler, monkeypatch):
    path = "api.curated_slicks/items"
    missing = await client.get("api.not_registered/items")
    assert missing.status_code == 404 and missing.headers["cache-control"] == "no-store"
    interval = await client.get(path + "?datetime=a/b/c")
    assert interval.status_code == 422 and "start/end" in interval.json()["detail"]
    for query in (
        "ids=",
        "ids=abc",
        "bbox=0,0,1,1&geom-column=",
        "bbox=oops,1,2,3",
        "bbox=nan,0,1,1",
        "bbox=1,1,0,0",
        "geometry=oops",
        "simplify=-1",
        "simplify=nan",
        "datetime=2025-05-02T00:00:00Z/2025-05-01T00:00:00Z",
        "filter-lang=cql2-json",
        "filter=classification%20%3D",
        "filter=misspelled%20IS%20NULL",
        "filter=classification%20%3D%20id",
        "properties=id,scne_id",
    ):
        assert (await client.get(f"{path}?{query}")).status_code == 422, query
    assert (await client.get(path + "?properties=")).json()["features"][0][
        "properties"
    ] == {}
    assert (
        await client.get("api.raw_detections/items?active=maybe")
    ).status_code == 422
    assert (
        await client.get("api.raw_detections/items?precursor_ids=%7B6%7D")
    ).status_code == 422
    assert (await client.get("api.area_catalog/items?bbox=0,0,1,1")).status_code == 422
    for suffix in ("&f=csv", "&count=exact"):
        empty = await client.get(
            path + "?ids=99999" + suffix, headers={"Accept": "text/csv"}
        )
        assert empty.status_code == 204 and not empty.content
    html = await client.get(path + "?bbox=0,0,1,1&limit=1&f=html")
    assert "<th>id</th>" not in html.text and "<th>ID</th>" in html.text
    assert str(html.url.copy_set_param("f", "geojson")) in unescape(html.text)

    assert "1666000" in html.text and "0.111" in html.text
    link = 'href="https://cerulean.skytruth.org/slicks/1"'
    assert (
        "https://cerulean.skytruth.org/slicks/1" in html.text and link not in html.text
    )
    prod = await client.get(
        html.url.copy_with(scheme="https", host="api.cerulean.skytruth.org")
    )
    assert link in prod.text
    assert "utm_campaign=" not in html.text
    detail = await client.get("api.curated_slicks/items/1?f=html")
    assert "<strong>id:</strong>" not in detail.text and "1666000" in detail.text
    assert "<td>2025-05-03 17:20:44 UTC</td>" in html.text
    assert "<strong>reviewed_at:</strong> 2025-05-03 17:20:44 UTC" in detail.text
    assert "<td>2025-05-01 00:00:00 UTC</td>" in html.text
    data = (await client.get("api.curated_slicks/items/1")).json()["properties"]
    assert data["reviewed_at"].startswith("2025-05-03T17:20:44.245124")
    csv = await client.get(path + "?ids=1&f=csv")
    assert "17:20:44.245124" in csv.text
    assert data["area_m2"] == 1665666.163758397
    assert data["fill_factor"] == 0.11113207635783515

    async def slow_count(self, conn, **kwargs):
        await conn.execute("SET statement_timeout='5ms'")
        await conn.execute("SELECT pg_sleep(0.1)")

    with monkeypatch.context() as patch:
        patch.setattr(handler.PgCollection, "_features_count_query", slow_count)
        timeout = await client.get(path + "?count=exact")
        assert timeout.status_code == 504 and "Narrow" in timeout.json()["detail"]


async def check_refresh(client, db):
    # The end alone can select a scene. A start in the window must not
    # select a scene whose latest update falls on the exclusive upper bound.
    for window, expected in (
        ("2025-05-06T00:00:00Z/2025-05-07T00:00:00Z", []),
        ("2025-05-07T02:00:00+02:00", [2, 3, 4]),
    ):
        result = await client.get(
            "api.scene_inventory/items",
            params={
                "datetime-column": "updated_at",
                "datetime": window,
                "count": "exact",
            },
        )
        assert result.status_code == 200, result.text
        assert result.json()["numberMatched"] == len(expected)
        assert [row["id"] for row in result.json()["features"]] == expected
    path = "api.raw_detections/items"
    for query in (
        "updated_since=2025-05-01",
        "updated-since=2025-05-01",
        "datetime_column=updated_at",
        "Datetime-Column=updated_at&datetime=2025-05-01T00:00:00Z/..",
        "datetime-column=updated_at",
        "datetime-column=updated_at&datetime=2025-05-01T00:00:00/..",
    ):
        assert (await client.get(f"{path}?{query}")).status_code == 422

    # A new match and a human label on an old image share one detection clock.
    start = db.execute("SELECT clock_timestamp()").fetchone()[0]
    db.execute("""
        INSERT INTO slick_to_source (id,slick,source,active,collated_score,geometry,geojson_fc)
        VALUES (21,3,2,true,0.4,'POINT(0 0)','{}');
        UPDATE slick_to_source SET rank=1 WHERE id=21;
        INSERT INTO hitl_slick (id,slick,"user",cls,update_time)
        SELECT 4,3,"user",cls,now() FROM hitl_slick WHERE id=2;
    """)
    db.commit()
    end = db.execute("SELECT clock_timestamp()").fetchone()[0]
    params = {
        "datetime-column": "updated_at",
        "datetime": f"{start.isoformat()}/{end.isoformat()}",
    }
    stamps = set()
    ids = {"raw_detections": 3, "curated_slicks": 3, "source_associations": 21}
    for view, key in ids.items():
        response = await client.get(f"api.{view}/items", params=params)
        assert response.headers["cache-control"] == "no-cache"
        (feature,) = response.json()["features"]
        assert feature["id"] == key
        props = feature["properties"]
        field = (
            "slick_classification"
            if view == "source_associations"
            else "classification"
        )
        assert props[field] == "VESSEL"
        stamps.add(props["updated_at"])
        if view == "raw_detections":
            assert props["source_count"] == 1
        if view != "source_associations":
            assert props["verified_source_count"] == 0
    assert len(stamps) == 1 and None not in stamps
    (scene,) = (await client.get("api.scene_inventory/items", params=params)).json()[
        "features"
    ]
    assert scene["properties"]["updated_at"] in stamps
    assert scene["properties"]["curated_slick_count"] == 1

    # A later human review removes the slick and its match from curated results.
    db.execute(
        "UPDATE hitl_slick SET cls=(SELECT id FROM cls WHERE short_name='LAND') WHERE id=4"
    )
    db.commit()
    params["datetime"] = f"{end.isoformat()}/.."
    (changed,) = (await client.get(path, params=params)).json()["features"]
    assert changed["id"] == 3 and changed["properties"]["is_curated"] is False
    matches = await client.get("api.source_associations/items?slick_id=3")
    assert matches.headers["cache-control"] == "no-cache"
    assert matches.json()["features"] == []

    # Removing the last match still signals the parent, even with no pairs left.
    db.execute("DELETE FROM hitl_slick WHERE id=4")
    db.execute("DELETE FROM slick_to_source WHERE id=21")
    db.commit()
    (changed,) = (await client.get(path, params=params)).json()["features"]
    assert changed["properties"]["source_count"] == 0
    assert changed["properties"]["verified_source_count"] is None


async def check_curated_sources(client):
    path = "api.curated_slicks/items"
    dark = await client.get(f"{path}?source_type=DARK")
    assert (
        dark.status_code == 422 and "api.source_associations" in dark.json()["detail"]
    )
    vessel = "source_type=VESSEL&source_ext_id=001234567"
    # Slick 1 touches both areas. Slick 3 touches one but its vessel pair is inactive.
    combined = f"{path}?{vessel}&area_id=EEZ:5677,IHO:5677&limit=1"
    result = await client.get(combined + "&count=exact")
    assert result.json()["numberMatched"] == 1
    (slick,) = result.json()["features"]
    assert slick["id"] == 1
    assert slick["properties"]["source_ids"] == {
        "VESSEL": ["001234567"],
        "INFRA": ["p1"],
        "DARK": ["D85"],
    }
    dark_pair = await client.get(f"{path}?source_type=DARK&source_ext_id=D85")
    assert [f["id"] for f in dark_pair.json()["features"]] == [1]
    assert "next" not in (await client.get(combined)).links
    for extra in (
        "offset=1",
        "cursor=1",
        "bbox=5,5,6,6",
        "filter=id%20%3D%203",
        "classification=NATURAL",
    ):
        assert (await client.get(f"{combined}&{extra}")).json()["features"] == []

    # The verified infrastructure match has a negative score. Its slick still qualifies.
    infra = await client.get(f"{path}?source_type=INFRA&source_ext_id=p1")
    assert [f["id"] for f in infra.json()["features"]] == [1]
    for query in (
        f"{vessel}&area_id=EEZ:14",
        "source_type=VESSEL&source_ext_id=1234567",
        "source_type=VESSEL&source_ext_id=p1",
        "source_type=VESSEL&source_ext_id=rejected",
        "source_type=VESSEL&source_ext_id=zero",
    ):
        assert (await client.get(f"{path}?{query}")).json()["features"] == [], query

    for query in (
        "source_type=VESSEL",
        "source_ext_id=001234567",
        "source_type=VESSEL&source_ext_id=",
        f"{vessel}&source_type=INFRA",
        f"{vessel}&source_ext_id=1234567",
        f"{vessel}&area_id=EEZ:12",
    ):
        assert (await client.get(f"{path}?{query}")).status_code == 422, query
    assert (await client.get(f"{path}/1?{vessel}")).status_code == 422
    assert (await client.get(f"api.raw_detections/items?{vessel}")).status_code == 422
    assert (
        await client.get("api.source_associations/items?source_type=VESSEL")
    ).status_code == 200


async def check_areas(client):
    async def ids(path, **params):
        response = await client.get(f"api.{path}/items", params=params)
        assert response.status_code == 200, response.text
        return [f["id"] for f in response.json()["features"]]

    assert await ids("area_type_catalog") == ["EEZ", "IHO", "MPA"]
    assert await ids("area_catalog") == [
        "EEZ:14",
        "EEZ:5677",
        "IHO:5677",
        "MPA:007",
        "MPA:2628",
    ]
    assert await ids("area_catalog", q="fRENch") == ["EEZ:5677", "MPA:007"]
    assert await ids("area_catalog", q=" fRaNcE ") == ["EEZ:14", "EEZ:5677"]
    assert await ids("area_catalog", q="fra", area_type="MPA") == []
    assert await ids("area_catalog", q="monaco") == ["EEZ:14"]
    assert await ids("area_catalog", q="205677") == []
    assert await ids("area_catalog", q="zone 205677") == ["EEZ:14"]
    assert await ids("area_catalog", q="101") == []
    assert await ids("area_catalog", q="mediterranean", area_type="IHO") == ["IHO:5677"]
    assert await ids("area_catalog", q="5677") == ["EEZ:5677", "IHO:5677"]
    assert await ids("area_catalog", q="5677", area_type="EEZ") == ["EEZ:5677"]
    assert await ids("area_catalog", q="007") == ["MPA:007"]
    assert await ids("area_catalog", q="7") == []
    for term in ("2628", "reef parcel"):
        assert await ids("area_catalog", q=term) == ["MPA:2628"]
    for term in ("567", "05677", "%", "_", "O'Brien"):
        assert await ids("area_catalog", q=term) == []
    area = (await client.get("api.area_catalog/items/EEZ:5677")).json()["properties"]
    assert area["identifiers"] == {"MRGID": "5677"}
    assert area["area_version"] == "1"
    assert await ids("area_associations", slick_id=1) == [
        "1:EEZ:5677",
        "1:IHO:5677",
        "1:MPA:2628",
    ]
    assert await ids("area_associations", limit=2) == ["1:EEZ:5677", "1:IHO:5677"]
    assert (await client.get("api.area_associations/items/unknown")).status_code == 404
    assert await ids("area_associations", area_id="MPA:2628") == [
        "1:MPA:2628",
        "3:MPA:2628",
    ]
    assert await ids("curated_slicks", area_id="MPA:2628") == [1, 3]
    assert await ids("curated_slicks", area_id="MPA:007") == []
    match = (await client.get("api.area_associations/items/1:MPA:2628")).json()[
        "properties"
    ]
    assert match["area_id"] == "MPA:2628"
    assert match["area_version"] == "1"
    policy = (await client.get("api.area_type_catalog/items/EEZ")).json()["properties"]
    assert (policy["match_method"], policy["buffer_m"]) == ("intersection", 0)
    assert policy["identifier_names"] == ["MRGID"]
    slick = (await client.get("api.curated_slicks/items?area_id=EEZ:5677")).json()[
        "features"
    ][0]
    assert slick["properties"]["area_ids"] == {
        "EEZ": ["EEZ:5677"],
        "IHO": ["IHO:5677"],
        "MPA": ["MPA:2628"],
    }
    assert await ids("curated_slicks", area_id="EEZ:5677") == [1]
    assert await ids("curated_slicks", area_id="EEZ:14") == []
    assert (
        await ids(
            "curated_slicks", area_id="EEZ:5677", datetime="2025-05-02T00:00:00Z/.."
        )
        == []
    )
    assert await ids("curated_slicks", area_id="EEZ:5677,IHO:5677", bbox="5,5,6,6") == [
        3
    ]
    path = "api.curated_slicks/items?area_id=EEZ:5677,IHO:5677&limit=1"
    assert (await client.get(path + "&count=exact")).json()["numberMatched"] == 2
    page = await client.get(path)
    assert page.headers["cache-control"] == "no-cache"
    assert page.json()["features"][0]["id"] == 1
    assert (await client.get(page.links["next"]["url"])).json()["features"][0][
        "id"
    ] == 3
    assert (await client.get(path + "&offset=1")).json()["features"][0]["id"] == 3
    for query in (
        "AREA_ID=101",
        "area-id=101",
        "area_ids=106",
        "scne_id=42",
        "slick_id=1",
        "area_id=104",
        "area_id=EEZ:5677,EEZ:12",
        "area_id=MPA:7",
        "area_id=MPA:2628,",
        "area_id=eez:5677",
        "area_id=x",
        "area_id=1&area_id=2",
        "q=x",
        "area_type=EEZ",
    ):
        assert (
            await client.get("api.curated_slicks/items?" + query)
        ).status_code == 422
    for query in (
        "area_type=eez",
        "area_type=EEZ,IHO",
        "identifiers=x",
        "q=",
        "bbox=0,0,1,1",
    ):
        assert (await client.get("api.area_catalog/items?" + query)).status_code == 422


async def check_pagination(client, handler, monkeypatch):
    monkeypatch.delenv("K_SERVICE", raising=False)
    path = "api.raw_detections/items"
    empty = await client.get(path + "?filter-lang=cql2-json&filter=false&cursor=1")
    assert empty.json()["features"] == [] and "next" not in empty.links
    params = {
        "limit": 2,
        "bbox": "0,0,6,6",
        "active": "true",
        "properties": "scene_id",
        "datetime": "2025-05-01T00:00:00Z/2025-05-02T00:00:00Z",
        "filter": "classification IS NULL OR id = 1",
    }
    exact = await client.get(path, params={**params, "count": "exact", "limit": 100})
    expected = [f["id"] for f in exact.json()["features"]]
    assert exact.json()["numberMatched"] == len(expected) == 5
    counted = await client.get(path, params={**params, "count": "exact"})
    assert counted.links["next"]["url"].startswith("http://test/")
    assert httpx.URL(counted.links["next"]["url"]).params["offset"] == "2"
    assert (await client.get(counted.links["next"]["url"])).json()["numberMatched"] == 5
    legacy = await client.get("public.cls/items?limit=1&extra=x")
    assert legacy.json()["numberMatched"] > 1

    with monkeypatch.context() as patch:
        patch.setenv("K_SERVICE", "test-tipg")
        counted = await client.get(path, params={**params, "count": "exact"})
        assert counted.links["next"]["url"].startswith("https://test/")
        patch.setattr(
            handler.PgCollection,
            "_features_count_query",
            lambda *a, **kw: pytest.fail("unexpected exact count"),
        )
        first = await client.get(path, params={**params, "count": "none"})
        assert first.links["next"]["url"].startswith("https://test/")
        assert all(
            link["href"].startswith("https://test/") for link in first.json()["links"]
        )
        assert first.json()["numberMatched"] is None
        assert first.json()["numberReturned"] == 2
        second = await client.get(first.links["next"]["url"])
        assert second.url.params["cursor"] == str(expected[1])
        assert "offset" not in second.url.params
        last = await client.get(second.links["next"]["url"])
        assert [
            f["id"] for p in (first, second, last) for f in p.json()["features"]
        ] == expected
        assert "next" not in last.links
        curated = (
            "api.curated_slicks/items?limit=1&bbox=0,0,6,6&filter=source_count%20>=0"
        )
        head = await client.get(curated)
        tail = await client.get(head.links["next"]["url"])
        skipped = await client.get(curated + "&offset=1")
        assert skipped.json()["features"] == tail.json()["features"]
        assert [f["id"] for f in tail.json()["features"]] == [3]
        assert "next" not in tail.links and "next" not in skipped.links
        assert (await client.get(curated + "&offset=2")).json()["features"] == []
        for p, following in [(first, second), (second, last)]:
            url = next(
                link["href"] for link in p.json()["links"] if link["rel"] == "next"
            )
            assert (await client.get(url)).json()["features"] == following.json()[
                "features"
            ]
        for url in (path + "?sortby=-id", "api.classification_catalog/items?sortby=id"):
            page = await client.get(url + "&limit=1")
            assert httpx.URL(page.links["next"]["url"]).params["offset"] == "1"
            assert (await client.get(url + "&cursor=1")).status_code == 422
        for option in (
            "cursor=a",
            "cursor=-1",
            "cursor=9223372036854775808",
            "cursor=1&count=exact",
            "count=estimate",
            "active=true&active=false",
            "limit=0",
        ):
            assert (await client.get(path + "?" + option)).status_code == 422
        assert (await client.get(path + "?geom-column=bogus")).status_code == 404
        maximum = handler.features_settings.max_features_per_query
        assert (await client.get(path + f"?limit={maximum}")).status_code == 200
        assert (await client.get(path + f"?limit={maximum + 1}")).status_code == 422
        html = await client.get(path + "?limit=1&f=html")
        assert "cursor=1" in html.text and "Math.ceil(None" not in html.text
        csv = await client.get(path + "?limit=1&f=csv&tag=a&tag=b")
        assert "tag=a&tag=b&cursor=1" in csv.links["next"]["url"]


@pytest.mark.asyncio
async def test_v2_query_rules(postgresql, monkeypatch):
    """Check v2 sorting, filters, formats and connection limits on tied rows."""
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
    root = Path(__file__).resolve().parents[2]
    command.upgrade(Config(str(root / "alembic.ini")), "head")
    # Slicks 1-8 share a scene time. Only slicks 2 and 5 have a scored source.
    postgresql.execute("""
        INSERT INTO trigger (trigger_logs, trigger_type) VALUES ('', 'test');
        INSERT INTO sentinel1_grd (id, scene_id, start_time, end_time, url, geometry)
        VALUES (1, 'SCENE', '2025-05-01 12:00', '2025-05-01 12:01', '',
                ST_MakeEnvelope(0,0,2,2,4326));
        INSERT INTO orchestrator_run (id, inference_start_time, inference_end_time, trigger,
            model, inference_run_logs, geometry, sentinel1_grd, success, sea_ice_date)
        SELECT 1, '2025-05-01 13:00', '2025-05-01 14:00', (SELECT min(id) FROM trigger),
               min(id), '', ST_MakeEnvelope(0,0,2,2,4326), 1, true, '2025-05-01' FROM model;
        INSERT INTO slick (id, slick_timestamp, create_time, geometry, active,
                           orchestrator_run, inference_idx, cls)
        SELECT n, CASE WHEN n=9 THEN timestamp '2025-05-02 12:00:00.5' ELSE '2025-05-01 12:00' END,
               timestamp '2025-05-03' + n * interval '1 hour',
               ST_Multi(ST_MakeEnvelope(0,0,1,1,4326)), true, 1, 1,
               (SELECT id FROM cls WHERE short_name='VESSEL') FROM generate_series(1,9) n;
        UPDATE slick SET geometric_slick_potential=0.9;
        INSERT INTO users (email) VALUES ('review@example.org');
        INSERT INTO hitl_slick (slick, "user", cls, update_time)
        SELECT 4, u.id, c.id, '2025-05-04 08:30' FROM users u, cls c
        WHERE u.email='review@example.org' AND c.short_name='INFRA';
        INSERT INTO source (id, type, ext_id)
        SELECT 1, id, '001234567' FROM source_type WHERE short_name='VESSEL';
        INSERT INTO slick_to_source (id, slick, source, active, collated_score,
                                     hitl_verification, hitl_time, geometry, geojson_fc)
        VALUES (1, 2, 1, true, 0.4, NULL, NULL, 'POINT(0 0)', '{}'),
               (2, 5, 1, true, 0.7, true, '2025-05-05 09:15', 'POINT(0 0)', '{}');
    """)
    postgresql.commit()
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("DB_MAX_CONN_SIZE", "4")
    monkeypatch.setenv("TIPG_DB_SCHEMAS", '["public","api"]')
    monkeypatch.setenv("TIPG_DB_ONLY_SPATIAL_TABLES", "false")
    monkeypatch.setenv("TIPG_DB_SPATIAL_EXTENT", "false")
    monkeypatch.setenv("TIPG_DB_DATETIME_EXTENT", "false")
    monkeypatch.setenv("TIPG_SORT_COLUMNS", "false")
    views = "curated_slicks raw_detections scene_inventory source_associations area_associations"
    monkeypatch.setenv(
        "TIPG_DB_TABLES",
        json.dumps(["public.cls", *(f"api.{view}" for view in views.split())]),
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
        await check_total_order(client, handler)
        await check_time_filters(client)
        await check_rejected_filters(client)
        await check_source_type_case(client)
        await check_tile_filters(client)
        await check_csv_json(client)
        await check_connection_share(client, handler, monkeypatch)


async def _ids(client, path, **params):
    response = await client.get(path, params=params)
    assert response.status_code == 200, response.text
    return [feature["id"] for feature in response.json()["features"]]


async def check_total_order(client, handler):
    async def walk(**params):
        rows = []
        page = await client.get("api.curated_slicks/items", params=params)
        while True:
            rows += [feature["id"] for feature in page.json()["features"]]
            if "next" not in page.links:
                return rows
            page = await client.get(page.links["next"]["url"])

    for sortby, expected in {
        "slick_timestamp": [1, 2, 3, 4, 5, 6, 7, 8, 9],
        "-slick_timestamp": [9, 8, 7, 6, 5, 4, 3, 2, 1],
        "classification,-slick_timestamp": [4, 9, 8, 7, 6, 5, 3, 2, 1],
        # Unscored slicks come last in both directions.
        "max_source_score": [2, 5, 1, 3, 4, 6, 7, 8, 9],
        "-max_source_score": [5, 2, 9, 8, 7, 6, 4, 3, 1],
        "-id": [9, 8, 7, 6, 5, 4, 3, 2, 1],
    }.items():
        for extra in ({}, {"count": "exact"}):
            assert await walk(sortby=sortby, limit=2, **extra) == expected, sortby

    # These orders must match their indexes. NULLS LAST would bypass them.
    catalog = handler.app.state.collection_catalog["collections"]
    for view, sortby, expected in (
        ("curated_slicks", "-slick_timestamp", "slick_timestamp DESC, id DESC"),
        ("curated_slicks", "-id", "id DESC"),
        ("source_associations", "-slick_id", "slick_id DESC, id DESC"),
        ("area_associations", "slick_id,area_id", "slick_id, area_id"),
    ):
        collection = handler._PagedCollection.model_construct(
            **vars(catalog[f"api.{view}"])
        )
        assert str(collection._sortby(sortby)) == f"ORDER BY {expected}"


async def check_time_filters(client):
    curated, sources = "api.curated_slicks/items", "api.source_associations/items"
    for path, column, utc, offset, expected in (
        (curated, "slick_timestamp", "2025-05-02T12:00:00.5Z", "2025-05-02T19:00:00.5+07:00", 9),
        (curated, "created_at", "2025-05-03T03:00:00Z", "2025-05-02T22:00:00-05:00", 3),
        (curated, "reviewed_at", "2025-05-04T08:30:00Z", "2025-05-04T14:00:00+05:30", 4),
        (sources, "source_reviewed_at", "2025-05-05T09:15:00Z", "2025-05-05T10:15:00+01:00", 2),
        ("api.scene_inventory/items", "start_time", "2025-05-01T12:00:00Z", "2025-05-01T14:00:00+02:00", 1),
    ):  # fmt: skip
        for value in (utc, offset):
            literal = f"TIMESTAMP('{value}')"
            for params in (
                {"filter": f"{column} = {literal}"},
                {"filter": f"{column} BETWEEN {literal} AND {literal}"},
                {"filter": f"{column} IN ({literal})"},
                {
                    "filter": json.dumps(
                        {
                            "op": "=",
                            "args": [{"property": column}, {"timestamp": value}],
                        }
                    ),
                    "filter-lang": "cql2-json",
                },
                {column: value},
            ):
                assert await _ids(client, path, **params) == [expected], params
    for predicate, count in (
        ("sea_ice_date = DATE('2025-05-01')", 9),
        ("sea_ice_date > DATE('2025-05-01')", 0),
        ("slick_timestamp >= DATE('2025-05-02')", 1),
    ):
        assert len(await _ids(client, curated, filter=predicate)) == count, predicate
    assert len(await _ids(client, curated, sea_ice_date="2025-05-01")) == 9


async def check_rejected_filters(client):
    path = "api.curated_slicks/items"
    assert await _ids(client, path, filter="id BETWEEN 3 AND 5") == [3, 4, 5]
    assert await _ids(client, path, filter="NOT id BETWEEN 3 AND 8") == [1, 2, 9]
    for predicate in (
        "nofunc(id) = 1",
        "count(id) = 1",
        "S_INTERSECTS(geometry,'oops')",
        "S_CONTAINS(POLYGON((0 0,1 0,1 1,0 0)),geometry)",
        "slick_timestamp T_DURING INTERVAL('2025-05-01T00:00:00Z','2025-05-02T00:00:00Z')",
        "jsonb_object_keys(source_ids) = 'VESSEL'",
        "nextval('slick_id_seq') = 1",
        "sea_ice_date = DATE('2025-13-01')",
        "INCLUDE",
    ):
        for target in (path, "api.curated_slicks/tiles/WebMercatorQuad/0/0/0"):
            response = await client.get(target, params={"filter": predicate})
            assert response.status_code == 422, predicate
            assert "filter" in response.json()["detail"], predicate


async def check_source_type_case(client):
    pairs, slicks = "api.source_associations/items", "api.curated_slicks/items"
    for code in ("VESSEL", "vessel", "Vessel"):
        assert await _ids(client, pairs, source_type=code) == [1, 2]
        params = {"source_type": code, "source_ext_id": "001234567"}
        assert await _ids(client, slicks, **params) == [2, 5]
    for query in (
        f"{pairs}?source_type=typo",
        f"{slicks}?source_type=typo&source_ext_id=001234567",
        f"{slicks}?source_type=dark",
    ):
        assert (await client.get(query)).status_code == 422, query


async def check_tile_filters(client):
    path = "api.curated_slicks/tiles/WebMercatorQuad/0/0/0"

    async def tile(query):
        response = await client.get(f"{path}?{query}")
        assert response.status_code == 200, response.text
        return response.content

    # INFRA is a subclass of ANTHRO. Only slick 4 has a reviewed class.
    assert await tile("classification=anthro") == await tile("ids=4")
    assert await tile("datetime=2025-05-02T00:00:00Z/..") == await tile("ids=9")
    for query in (
        "typo=1",
        "cursor=5",
        "area_id=1",
        "classification=typo",
        "datetime=2025-05-02",
        "datetime=2025-05-02T00:00:00Z/2025-05-01T00:00:00Z",
        "filter=typo%20%3D%201",
        "properties=",
    ):
        response = await client.get(f"{path}?{query}")
        assert response.status_code == 422, query


async def check_csv_json(client):
    expected = {"VESSEL": ["001234567"]}
    for query in ("/2?f=csv", "?ids=2&f=csv", "?ids=2&f=csv&count=exact"):
        response = await client.get(f"api.curated_slicks/items{query}")
        (row,) = csv.DictReader(response.text.splitlines())
        assert json.loads(row["source_ids"]) == expected, query
        assert row["area_ids"] == ""
    result = await client.get("api.curated_slicks/items?ids=2&f=json")
    assert result.json()[0]["source_ids"] == expected


async def check_connection_share(client, handler, monkeypatch):
    """V2 gets 2 of these 4 connections and returns them on every path."""
    path = "api.curated_slicks/items"
    pool = handler.app.state.pool
    with monkeypatch.context() as patch:
        patch.setattr(type(pool), "wait", 0.1)
        v2 = handler._curated_request.set(True)
        async with pool.acquire() as conn, pool.acquire():
            handler._curated_request.reset(v2)
            assert await conn.fetchval("SHOW plan_cache_mode") == "force_custom_plan"
            busy = await client.get(path)
            assert busy.status_code == 503 and int(busy.headers["retry-after"]) > 0
            assert busy.json()["detail"].startswith("The API is busy")
            legacy = await client.get("public.cls/items?limit=1")
            assert legacy.status_code == 200

    # A disconnected client cancels its request, waiting or running.
    slow = {"filter": "pg_sleep(5) IS NOT NULL"}
    tasks = [asyncio.create_task(client.get(path, params=slow)) for _ in range(3)]
    await asyncio.sleep(0.2)
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    # One request takes up to three connections in turn. More of them than there
    # are slots must finish, whatever their outcome.
    async with asyncio.timeout(10):
        responses = await asyncio.gather(
            *(
                client.get(f"api.curated_slicks/{query}")
                for query in (
                    "items?classification=ANTHRO&source_type=VESSEL&source_ext_id=1",
                    "items?f=csv",
                    "items?count=exact",
                    "items?filter=nofunc(id)%20%3D%201",
                    "tiles/WebMercatorQuad/0/0/0",
                )
                * 3
            )
        )
    assert [r.status_code for r in responses] == [200, 200, 200, 422, 200] * 3
