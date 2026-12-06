"""Integration checks for the additive source geometry migration on PostGIS."""

import subprocess
from pathlib import Path

import httpx
import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from psycopg.types.json import Jsonb


ROOT = Path(__file__).resolve().parents[2]
BASE = "9c73b5c1d2e4"
REVISION = "f4b29a603d81"


@pytest.fixture
def geometry_db(postgresql, monkeypatch):
    info = postgresql.info
    url = sa.URL.create(
        "postgresql",
        username=info.user,
        password=info.password or None,
        host=info.host,
        port=info.port,
        database=info.dbname,
    )
    monkeypatch.setenv("DB_URL", url.render_as_string(hide_password=False))
    # Earlier revisions import external AOI datasets. These tests only need their schema.
    monkeypatch.setattr(
        httpx,
        "get",
        lambda *_args, **_kwargs: httpx.Response(
            200, json={"type": "FeatureCollection", "features": []}
        ),
    )
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "alembic"))
    command.upgrade(config, BASE)
    postgresql.execute("""
        INSERT INTO source (id, type, ext_id)
        SELECT 1, id, 'test-vessel' FROM source_type WHERE short_name='VESSEL';
        INSERT INTO sentinel1_grd (id, scene_id, start_time, end_time, url, geometry)
        VALUES (1,'test-scene',now(),now(),'local','POLYGON((0 0,0 1,1 1,0 0))');
        INSERT INTO trigger (id,trigger_type,trigger_logs) VALUES (1,'MANUAL','');
        INSERT INTO orchestrator_run
            (id,model,trigger,sentinel1_grd,inference_start_time,inference_end_time,inference_run_logs,geometry)
        SELECT 1,min(id),1,1,now(),now(),'','POLYGON((0 0,0 1,1 1,0 0))' FROM model;
        INSERT INTO slick (id,slick_timestamp,orchestrator_run,inference_idx,active,geometry)
        SELECT n,now(),1,0,true,'MULTIPOLYGON(((0 0,0 1,1 1,0 0)))' FROM generate_series(1,2) n;
        INSERT INTO slick_to_source (slick,source,rank,active,hitl_notes,geometry,geojson_fc)
        VALUES (1,1,1,true,'review','LINESTRING(0 0,1 1)','{"type":"FeatureCollection","features":[]}');
    """)
    postgresql.commit()
    command.upgrade(config, REVISION)
    return postgresql, config, url


def point_fc(properties, feature_id="0"):
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": feature_id,
                "properties": properties,
                "geometry": {"type": "Point", "coordinates": [1, 2]},
            }
        ],
    }


def test_additive_source_geom(geometry_db):
    db, config, url = geometry_db
    assert db.execute("SELECT count(*) FROM source_geom").fetchone() == (0,)
    assert db.execute("""SELECT a.source_geom_id, d.geojson_fc=a.geojson_fc::jsonb
        FROM slick_to_source a JOIN slick_source_display d USING(id)""").fetchone() == (
        None,
        True,
    )
    vessel = point_fc(
        {"timestamp": "2026-01-01T00:00:00", "extrapolated": False, "ssvid": "123"},
        "first",
    )
    samples = [
        ("LINESTRING(1 2,3 4)", vessel, False, False),
        ("LINESTRING(1 2.000000000000001,3 4)", vessel, True, False),
        ("POINT(1 2)", point_fc({}), False, False),
        ("POINT(1 2)", point_fc({"legacy_speed": 3}), False, True),
    ]
    for shape, fc, separate_points, fallback in samples:
        sql = "SELECT public.get_or_create_source_geom(1,1,%s::geography,%s)"
        params = (shape, Jsonb(fc))
        (geom_id,) = db.execute(sql, params).fetchone()
        assert db.execute(sql, params).fetchone() == (geom_id,)
        assert db.execute(
            """SELECT source_geom_geojson(g), display_points IS NOT NULL,
            original_fc IS NOT NULL, ST_AsEWKB(geometry::geometry)=ST_AsEWKB(%s::geometry)
            FROM source_geom g WHERE id=%s""",
            (f"SRID=4326;{shape}", geom_id),
        ).fetchone() == (fc, separate_points, fallback, True)
    assert db.execute("SELECT count(*) FROM source_geom").fetchone() == (len(samples),)
    db.commit()
    for expected in ("UPDATE 1", "UPDATE 0"):
        result = subprocess.run(
            [
                "psql",
                "-X",
                "-d",
                url.render_as_string(hide_password=False),
                "-v",
                "first_id=1",
                "-v",
                "last_id=1",
                "-f",
                str(ROOT / "scripts/backfill_source_geom.sql"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert expected in result.stdout
    assert (
        db.execute("""SELECT a.geojson_fc::jsonb=source_geom_geojson(g),
        ST_AsEWKB(a.geometry::geometry)=ST_AsEWKB(g.geometry::geometry), a.hitl_notes
        FROM slick_to_source a JOIN source_geom g ON g.id=a.source_geom_id""").fetchone()
        == (True, True, "review")
    )
    db.commit()
    command.downgrade(config, BASE)
    assert db.execute("""SELECT to_regclass('public.source_geom'), geojson_fc::jsonb, hitl_notes
                         FROM slick_to_source""").fetchone() == (
        None,
        {"type": "FeatureCollection", "features": []},
        "review",
    )


@pytest.mark.asyncio
async def test_asa_dual_writes_geometry(geometry_db):
    from cerulean_cloud.database_client import DatabaseClient, get_engine

    db, _, url = geometry_db
    db.execute("""
        INSERT INTO source (id,type,ext_id)
        SELECT id+100,id,short_name FROM source_type WHERE short_name IN ('INFRA','DARK','NATURAL')
    """)
    db.commit()
    engine = get_engine(url.set(drivername="postgresql+asyncpg"))
    point = point_fc({})
    vessel = point_fc(
        {"timestamp": "2026-01-01T00:00:00", "extrapolated": False, "ssvid": "123"},
        "first",
    )
    match = dict(
        source=1,
        active=True,
        rank=1,
        collated_score=0.5,
        coincidence_score=0.5,
        geojson_fc=vessel,
        geometry="LINESTRING(1 2,3 4)",
    )
    try:
        async with DatabaseClient(engine) as client:
            async with client.session.begin():
                for slick in (1, 2):
                    await client.insert_slick_to_source(
                        scene_id=1, slick=slick, **match
                    )
                for source, kind in db.execute(
                    "SELECT s.id,t.short_name FROM source s JOIN source_type t ON t.id=s.type WHERE s.id>100"
                ):
                    await client.insert_slick_to_source(
                        scene_id=None if kind == "NATURAL" else 1,
                        slick=1,
                        **(
                            match
                            | {
                                "source": source,
                                "geometry": "POINT(1 2)",
                                "geojson_fc": point,
                            }
                        ),
                    )
            rows = db.execute("""SELECT a.source_geom_id, a.geojson_fc::jsonb, public.source_geom_geojson(g),
                ST_AsEWKB(a.geometry::geometry)=ST_AsEWKB(g.geometry::geometry), a.hitl_notes
                FROM slick_to_source a JOIN source_geom g ON g.id=a.source_geom_id
                WHERE a.source=1 ORDER BY a.slick""").fetchall()
            assert len(rows) == 2 and rows[0][0] == rows[1][0]
            assert rows[0][1:] == (vessel, vessel, True, "review")
            assert db.execute("""SELECT t.short_name,a.source_geom_id IS NOT NULL,a.geojson_fc::jsonb
                FROM slick_to_source a JOIN source s ON s.id=a.source JOIN source_type t ON t.id=s.type
                WHERE s.id>100 ORDER BY t.short_name""").fetchall() == [
                ("DARK", True, point),
                ("INFRA", True, point),
                ("NATURAL", False, point),
            ]
            edited = point_fc(
                {
                    "timestamp": "2026-01-01T00:00:00",
                    "extrapolated": True,
                    "ssvid": "123",
                },
                "first",
            )
            async with client.session.begin():
                for _ in range(2):
                    await client.insert_slick_to_source(
                        scene_id=1,
                        slick=2,
                        **(match | {"geojson_fc": edited, "rank": 2}),
                    )
            assert db.execute(
                """SELECT a.source_geom_id<>%s, a.rank, d.geojson_fc, public.source_geom_geojson(g)
                FROM slick_to_source a JOIN source_geom g ON g.id=a.source_geom_id
                JOIN slick_source_display d ON d.id=a.id WHERE a.slick=2 AND a.source=1""",
                (rows[0][0],),
            ).fetchone() == (True, 2, edited, edited)
            # A rejected match also rolls back a newly proposed geometry.
            with pytest.raises(sa.exc.IntegrityError):
                async with client.session.begin():
                    await client.insert_slick_to_source(
                        scene_id=1,
                        slick=-1,
                        **(match | {"geometry": "LINESTRING(1 2,5 6)"}),
                    )
            assert db.execute(
                "SELECT count(*) FROM source_geom WHERE source_id=1"
            ).fetchone() == (2,)
    finally:
        await engine.dispose()
