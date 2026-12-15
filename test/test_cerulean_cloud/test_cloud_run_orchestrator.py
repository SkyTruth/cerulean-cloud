import json
import math
import os
import sys
import weakref
from base64 import b64decode
from datetime import date, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import geojson
import geopandas as gpd
import git
import httpx
import numpy as np
import pytest
import rasterio
import torch
from geoalchemy2.shape import to_shape
from global_land_mask import globe
from rasterio.io import MemoryFile
from rasterio.plot import reshape_as_image
from shapely.geometry import LineString, MultiPolygon, Polygon, box, mapping, shape

import cerulean_cloud
import cerulean_cloud.cloud_run_orchestrator.handler as orchestrator_handler
import cerulean_cloud.database_client as database_client
from cerulean_cloud import database_schema
from cerulean_cloud.cloud_run_infer.schema import (
    InferenceResult,
    InferenceResultStack,
)
from cerulean_cloud.cloud_run_orchestrator.clients import CloudRunInferenceClient
from cerulean_cloud.cloud_run_orchestrator.handler import (
    _orchestrate,
    calculate_centerlines,
    classify_geometry_background_mask,
    group_bounds_from_list_of_bounds,
    is_tile_over_water,
    make_cloud_log_url,
    offset_group_shape_from_base_tiles,
)
from cerulean_cloud.cloud_run_orchestrator.schema import OrchestratorInput
from cerulean_cloud.models import BaseModel, FASTAIUNETModel, b64_image_to_array
from cerulean_cloud.roda_sentinelhub_client import RodaSentinelHubClient
from cerulean_cloud.tiling import TMS, offset_bounds_from_base_tiles
from cerulean_cloud.titiler_client import TitilerClient

S1_ID = "S1A_IW_GRDH_1SDV_20200729T034859_20200729T034924_033664_03E6D3_93EF"


def get_base_tile_3band(*args, **kwargs):
    with rasterio.open(
        "test/test_cerulean_cloud/fixtures/tile_512_512_3band.png"
    ) as src:
        ar = reshape_as_image(src.read())
    return ar


@pytest.mark.skip
@patch.object(
    cerulean_cloud.titiler_client.TitilerClient, "get_base_tile", get_base_tile_3band
)
def test_create_fixture_inference(
    url="https://0xshe4bmk8.execute-api.eu-central-1.amazonaws.com/",
    inference_url="https://cerulean-cloud-staging-cr-infer-49b-5qkjkyomta-ew.a.run.app",
):
    titiler_client = TitilerClient(url=url)
    S1_ID = "S1A_IW_GRDH_1SDV_20200729T034859_20200729T034924_033664_03E6D3_93EF"

    tiles = list(TMS.tiles(*titiler_client.get_bounds(S1_ID), [10], truncate=False))
    tile = tiles[20]

    inference_client = CloudRunInferenceClient(
        url=inference_url, titiler_client=titiler_client
    )

    res = inference_client.get_tile_inference(None, tile=tile)
    print(res)

    array = b64_image_to_array(res.classes)

    with rasterio.open(
        "test/test_cerulean_cloud/fixtures/classes_512_512.png",
        "w",
        driver="PNG",
        height=array.shape[1],
        width=array.shape[2],
        count=array.shape[0],
        dtype=array.dtype,
        compress="deflate",
    ) as dst:
        dst.write(array)

    array = b64_image_to_array(res.confidence)

    with rasterio.open(
        "test/test_cerulean_cloud/fixtures/confidence_512_512.png",
        "w",
        driver="PNG",
        height=array.shape[1],
        width=array.shape[2],
        count=array.shape[0],
        dtype=array.dtype,
        compress="deflate",
    ) as dst:
        dst.write(array)

    with open("test/test_cerulean_cloud/fixtures/enc_classes_512_512.txt", "w") as dst:
        dst.write(res.classes)

    with open(
        "test/test_cerulean_cloud/fixtures/enc_confidence_512_512.txt", "w"
    ) as dst:
        dst.write(res.confidence)


@pytest.fixture
def fixture_titiler_client():
    return TitilerClient("some_url")


@pytest.fixture
def fixture_roda_sentinelhub_client():
    return RodaSentinelHubClient(url="some_url")


async def mock_get_tile_inference(
    http_client, tile=None, bounds=None, rescale=(0, 255)
):
    # with open("test/test_cerulean_cloud/fixtures/enc_classes_512_512.txt") as src:
    #     enc_classes = src.read()

    with open("test/test_cerulean_cloud/fixtures/enc_confidence_512_512.txt") as src:
        enc_confidence = src.read()
    return InferenceResultStack(
        stack=[
            InferenceResult(
                tile_probs_b64=enc_confidence,
                bounds=list(TMS.bounds(tile)) if tile else bounds,
            )
        ]
    )


async def mock_get_bounds(*args):
    return [32.989094, 43.338009, 36.540836, 45.235191]


async def mock_get_statistics(*args, **kwargs):
    return {"min": 1, "max": 10}


async def mock_get_product_info(*args, **kwargs):
    return json.load(open("test/test_cerulean_cloud/fixtures/productInfo.json"))


@pytest.mark.skip
@patch.object(
    cerulean_cloud.titiler_client.TitilerClient, "get_statistics", mock_get_statistics
)
@patch.object(
    cerulean_cloud.titiler_client.TitilerClient, "get_bounds", mock_get_bounds
)
@patch.object(
    cerulean_cloud.roda_sentinelhub_client.RodaSentinelHubClient,
    "get_product_info",
    mock_get_product_info,
)
@patch.object(
    cerulean_cloud.cloud_run_orchestrator.clients.CloudRunInferenceClient,
    "get_tile_inference",
    mock_get_tile_inference,
)
@pytest.mark.asyncio
async def test_orchestrator(
    httpx_mock, fixture_titiler_client, fixture_roda_sentinelhub_client, monkeypatch
):
    payload = OrchestratorInput(scene_id=S1_ID)
    with open(
        "test/test_cerulean_cloud/fixtures/MLXF_ais__sq_07a7fea65ceb3429c1ac249f4187f414_9c69e5b4361b6bc412a41f85cdec01ee.zip",
        "rb",
    ) as src:
        httpx_mock.add_response(content=src.read())

    res = await _orchestrate(
        payload, TMS, fixture_titiler_client, fixture_roda_sentinelhub_client, None
    )
    # max payload is 32 MB
    assert sys.getsizeof(res.json()) / 1000000 < 32
    assert res.ntiles == 66
    assert res.noffsettiles == 84
    assert res.base_inference
    assert res.offset_inference
    with MemoryFile(b64decode(res.base_inference)) as memfile:
        with memfile.open() as dataset:
            np_img = dataset.read()
            assert np_img.shape == (2, 3072, 5632)
    with MemoryFile(b64decode(res.offset_inference)) as memfile:
        with memfile.open() as dataset:
            np_img = dataset.read()
            assert np_img.shape == (2, 3584, 6144)

    assert res.classification
    assert len(res.classification["features"]) > 1


@pytest.mark.asyncio
async def test_orchestrate_releases_each_tileset_before_fetching_the_next(
    monkeypatch, fixture_titiler_client, fixture_roda_sentinelhub_client
):
    db = MagicMock(spec=orchestrator_handler.DatabaseClient)
    db.__aenter__.return_value = db
    db.session = MagicMock()
    db.get_db_model.return_value = database_schema.Model(
        type="FASTAIUNET", layers=["VV"], tile_width_px=512, zoom_level=9, scale=2
    )
    db.get_slick_to_aoi_accessor_configs.return_value = []
    db.deactivate_stale_slicks_from_scene_id.return_value = 0
    monkeypatch.setattr(orchestrator_handler, "DatabaseClient", lambda _: db)
    monkeypatch.setattr(fixture_titiler_client, "get_bounds", mock_get_bounds)
    monkeypatch.setattr(fixture_titiler_client, "get_statistics", mock_get_statistics)
    monkeypatch.setattr(
        fixture_roda_sentinelhub_client, "get_product_info", mock_get_product_info
    )

    class TileResult:
        pass

    live_results = weakref.WeakSet()
    stitched = []

    async def infer(bounds):
        assert not live_results
        # Tiles are widened in longitude to be square on the ground (scene is at 44.3 N).
        for minx, miny, maxx, maxy in bounds:
            assert (maxx - minx) * math.cos(math.radians(44.2866)) == pytest.approx(
                maxy - miny
            )
        results = [TileResult() for _ in bounds]
        live_results.update(results)
        return results

    def stitch(results, bounds):
        assert len(results) == len(bounds) > 0
        assert set(results) == set(live_results)
        features = geojson.FeatureCollection([])
        stitched.append(features)
        return features

    def ensemble(features, min_overlaps_to_keep):
        assert len(stitched) == 3
        assert all(a is b for a, b in zip(features, stitched, strict=True))
        assert not live_results
        return geojson.FeatureCollection([])

    monkeypatch.setattr(
        orchestrator_handler,
        "CloudRunInferenceClient",
        lambda **_: SimpleNamespace(run_parallel_inference=infer),
    )
    monkeypatch.setattr(
        orchestrator_handler,
        "get_model",
        lambda _: SimpleNamespace(
            postprocess_tileset=stitch, nms_feature_reduction=ensemble
        ),
    )
    result = await _orchestrate(
        OrchestratorInput(scene_id=S1_ID),
        TMS,
        fixture_titiler_client,
        fixture_roda_sentinelhub_client,
        None,
    )
    assert result.status == "Success"


def test_unet_stitch_places_tiles_and_releases_their_payloads():
    model = FASTAIUNETModel(model_dict={"cls_map": {}})
    # 1-degree tiles of 2 px; the last overlaps the first two and is stitched last.
    bounds = [[0, 0, 1, 1], [1, 0, 2, 1], [0, 1, 1, 2], [0.5, 0, 1.5, 1]]
    results = [
        InferenceResultStack(
            stack=[
                InferenceResult(
                    json_data=model.serialize(torch.full((1, 2, 2), float(value)))
                )
            ]
        )
        for value in (1, 2, 3, 4)
    ]
    results.insert(2, InferenceResultStack(stack=[]))  # a tile without data
    bounds.insert(2, [5, 5, 6, 6])

    scene, transform = model.stitch(results, [[b] for b in bounds])

    assert scene.tolist() == [[[3, 3, 0, 0], [3, 3, 0, 0], [1, 4, 4, 2], [1, 4, 4, 2]]]
    assert transform * (0, 0) == (0, 2) and transform * (4, 4) == (2, 0)
    # Each payload is 5.6 MB in production and the orchestrator is done with it.
    assert all(result.json_data == "" for stack in results for result in stack.stack)


def test_from_tiles_get_offset_shape():
    bounds = [32.989094, 43.338009, 36.540836, 45.235191]
    base_tiles = list(TMS.tiles(*bounds, [9], truncate=False))
    offset_image_shape = offset_group_shape_from_base_tiles(base_tiles, scale=2)
    assert offset_image_shape == (3584, 6144)


def test_from_bounds_get_offset_bounds():
    bounds = [32.989094, 43.338009, 36.540836, 45.235191]
    base_tiles = list(TMS.tiles(*bounds, [9], truncate=False))
    offset_tiles_bounds = offset_bounds_from_base_tiles(base_tiles)
    offset_bounds = group_bounds_from_list_of_bounds(offset_tiles_bounds)
    assert offset_bounds == pytest.approx(
        [
            32.5195312499997442,
            43.0664062500000568,
            36.7382812499997442,
            45.5273437500000568,
        ]
    )


def test_packed_ocean_mask_matches_original_grid():
    with np.load(globe._mask_filename) as dataset:
        original = dataset["mask"]
    packed = globe._mask.bits
    assert packed.nbytes * 8 == original.nbytes
    # Compare every cell without allocating another full-size mask.
    for start in range(0, original.shape[0], 128):
        rows = slice(start, start + 128)
        np.testing.assert_array_equal(
            np.unpackbits(packed[rows], axis=1, bitorder="little"), original[rows]
        )

    rng = np.random.default_rng(0)
    lat = np.r_[rng.uniform(-90, 90, 2000), -90, 90]
    lon = np.r_[rng.uniform(-180, 180, 2000), -180, 180]
    expected = original[globe.lat_to_index(lat), globe.lon_to_index(lon)]
    np.testing.assert_array_equal(globe.is_ocean(lat, lon), expected)
    np.testing.assert_array_equal(globe.is_land(lat, lon), ~expected)


def test_is_tile_over_water():
    # land and water
    bounds = [32.989094, 43.338009, 36.540836, 45.235191]
    base_tiles = list(TMS.tiles(*bounds, [9], truncate=False))
    offset_tiles_bounds = offset_bounds_from_base_tiles(base_tiles)
    assert len(base_tiles) == 66
    assert len(offset_tiles_bounds) == 84

    base_tiles_over_water = [t for t in base_tiles if is_tile_over_water(TMS.bounds(t))]
    assert len(base_tiles_over_water) == 59

    offset_bounds_over_water = [b for b in offset_tiles_bounds if is_tile_over_water(b)]
    assert len(offset_bounds_over_water) == 75

    # Fully over water
    bounds = [-13.461797, 37.952782, -10.128826, 39.863739]
    base_tiles = list(TMS.tiles(*bounds, [9], truncate=False))
    offset_tiles_bounds = offset_bounds_from_base_tiles(base_tiles)
    assert len(base_tiles) == 77
    assert len(offset_tiles_bounds) == 96

    base_tiles_over_water = [t for t in base_tiles if is_tile_over_water(TMS.bounds(t))]
    assert len(base_tiles_over_water) == 77

    offset_bounds_over_water = [b for b in offset_tiles_bounds if is_tile_over_water(b)]
    assert len(offset_bounds_over_water) == 96

    # Fully over land
    bounds = [
        -74.82934700262595,
        -2.2906399527608623,
        -72.28342220242573,
        -0.18418333168440187,
    ]
    base_tiles = list(TMS.tiles(*bounds, [9], truncate=False))
    offset_tiles_bounds = offset_bounds_from_base_tiles(base_tiles)
    assert len(base_tiles) == 56
    assert len(offset_tiles_bounds) == 72

    base_tiles_over_water = [t for t in base_tiles if is_tile_over_water(TMS.bounds(t))]
    assert len(base_tiles_over_water) == 0

    offset_bounds_over_water = [b for b in offset_tiles_bounds if is_tile_over_water(b)]
    assert len(offset_bounds_over_water) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bounds, expected_groups",
    [
        (
            [
                175.38292995222957,
                61.06949078480844,
                -179.34123633603335,
                62.88226850489882,
            ],
            2,
        ),
        ([32.989094, 43.338009, 36.540836, 45.235191], 1),
    ],
    ids=["antimeridian", "ordinary"],
)
async def test_orchestrator_keeps_inference_regions_compact(
    monkeypatch, bounds, expected_groups
):
    model_config = {
        "zoom_level": 9,
        "scale": 2,
        "tile_width_px": 512,
        "layers": ["VV"],
        "type": "MASKRCNN",
    }
    db_model = SimpleNamespace(
        **model_config,
        __table__=SimpleNamespace(
            columns=[SimpleNamespace(name=name) for name in model_config]
        ),
    )
    db_client = MagicMock()
    db_client.__aenter__.return_value = db_client
    for method, value in {
        "get_db_model": db_model,
        "get_cls_subtree_ids": {},
        "get_trigger": None,
        "get_layer": SimpleNamespace(short_name="VV"),
        "get_or_insert_sentinel1_grd": SimpleNamespace(
            start_time=datetime(2023, 7, 26), scene_id=S1_ID
        ),
        "deactivate_stale_slicks_from_scene_id": 0,
        "add_orchestrator": SimpleNamespace(id=1),
        "get_slick_to_aoi_accessor_configs": [{"short_name": "EEZ"}],
        "add_slick": SimpleNamespace(id=1),
        "insert_slick_to_aoi_from_dataframe": 0,
    }.items():
        setattr(db_client, method, AsyncMock(return_value=value))
    monkeypatch.setattr(orchestrator_handler, "DatabaseClient", lambda _: db_client)

    db_client.session.flush = AsyncMock()

    async def match_region(scene_bounds, scene_time, slicks):
        west, _, east, _ = scene_bounds
        assert 0 < east - west < 10
        assert all(west <= geom.centroid.x <= east for geom in slicks.geometry)
        return [{"EEZ": []} for _ in slicks.geometry]

    accessor = SimpleNamespace(
        short_name="EEZ",
        dataset_version="test",
        dataset_gs_uri=None,
        matches_for_scene=AsyncMock(side_effect=match_region),
    )
    monkeypatch.setattr(
        orchestrator_handler, "build_aoi_accessor", lambda *args, **kwargs: accessor
    )
    clients = []
    inferred_tilesets = []

    class InferenceClient:
        def __init__(self, **kwargs):
            self.envelope = kwargs["tileset_envelope_bounds"]
            west, _, east, _ = self.envelope
            assert -180 <= west < east <= 180
            assert east - west < 10
            assert kwargs["image_hw_pixels"][1] < 10_000
            # The reader holds the part of a dateline scene east of 180 at lon + 360.
            assert kwargs["lon_offset"] == (
                360 if west < 0 < expected_groups - 1 else 0
            )
            self.px_per_degree = [
                n / (self.envelope[i + 2] - self.envelope[i])
                for i, n in zip((1, 0), kwargs["image_hw_pixels"])
            ]
            clients.append(self)

        async def run_parallel_inference(self, tileset):
            assert len(tileset) < 150
            for tile_bounds in tileset:
                assert box(*self.envelope).covers(box(*tile_bounds))
                # Auxiliary rasters hold 512 px per window in each direction.
                west, south, east, north = tile_bounds
                assert (north - south) * self.px_per_degree[0] == pytest.approx(
                    512, abs=0.5
                )
                assert (east - west) * self.px_per_degree[1] == pytest.approx(
                    512, abs=0.5
                )
            inferred_tilesets.append(tileset)
            return [InferenceResultStack(stack=[]) for _ in tileset]

    monkeypatch.setattr(
        orchestrator_handler, "CloudRunInferenceClient", InferenceClient
    )

    def postprocess(results, nested_bounds):
        tile_bounds = [b[0] for b in nested_bounds]
        assert len(results) == len(tile_bounds)
        envelope = group_bounds_from_list_of_bounds(tile_bounds)
        assert envelope[2] - envelope[0] < 10
        west, south, east, north = envelope
        x, y = (west + east) / 2, (south + north) / 2
        # Where the region touches the antimeridian, put the slick within 1 km of it.
        x = 179.985 if east > 179.99 else -179.995 if west < -179.99 else x
        return geojson.FeatureCollection(
            [
                geojson.Feature(
                    geometry=mapping(box(x, y, x + 0.01, y + 0.01)),
                    properties={"inf_idx": 1, "machine_confidence": 0.9},
                )
            ]
        )

    model = MagicMock()
    model.postprocess_tileset.side_effect = postprocess
    model.nms_feature_reduction.side_effect = lambda features, **_: (
        geojson.FeatureCollection([f for fc in features for f in fc["features"]])
    )
    monkeypatch.setattr(orchestrator_handler, "get_model", lambda _: model)
    monkeypatch.setattr(
        orchestrator_handler,
        "get_landmask_gdf",
        # Land at the scene's latitudes, far from it in longitude.
        lambda: gpd.GeoDataFrame(geometry=[box(-10, -90, 10, 90)], crs="EPSG:4326"),
    )
    monkeypatch.setattr(
        orchestrator_handler, "get_sea_ice_mask", lambda _: (None, None)
    )
    monkeypatch.setattr(
        orchestrator_handler, "calculate_centerlines", lambda *_: ({}, 1.0)
    )
    monkeypatch.setattr(orchestrator_handler, "add_to_asa_queue", MagicMock())
    titiler = MagicMock()
    titiler.get_bounds = AsyncMock(return_value=bounds)
    titiler.get_statistics = AsyncMock(return_value={})
    roda = SimpleNamespace(get_product_info=AsyncMock(return_value={}))

    result = await _orchestrate(
        OrchestratorInput(scene_id=S1_ID), TMS, titiler, roda, None
    )

    assert result.status == "Success"
    assert accessor.matches_for_scene.await_count == expected_groups
    assert len(clients) == expected_groups
    assert len(inferred_tilesets) == expected_groups * 3
    assert model.postprocess_tileset.call_count == expected_groups * 3
    assert model.nms_feature_reduction.call_count == expected_groups
    saved_geometries = [
        shape(call.args[2]) for call in db_client.add_slick.call_args_list
    ]
    assert len(saved_geometries) == expected_groups * 3
    assert all(g.bounds[2] - g.bounds[0] < 0.02 for g in saved_geometries)
    if expected_groups == 2:
        assert any(g.bounds[0] < -179.99 for g in saved_geometries)
        assert any(g.bounds[2] > 179.99 for g in saved_geometries)
    assert db_client.add_orchestrator.return_value.success is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bounds, land_filter_error",
    [
        ([-180.0, 61.0, 180.0, 62.0], None),
        ([32.989094, 43.338009, 36.540836, 45.235191], ValueError("latitude > 90")),
    ],
    ids=["unsplit-antimeridian-bounds", "land-filter-error"],
)
async def test_orchestrator_returns_a_status_before_any_database_write(
    monkeypatch, bounds, land_filter_error
):
    model_config = {"zoom_level": 9, "scale": 2, "tile_width_px": 512}
    db_model = SimpleNamespace(
        **model_config,
        __table__=SimpleNamespace(
            columns=[SimpleNamespace(name=name) for name in model_config]
        ),
    )
    db_client = MagicMock()
    db_client.__aenter__.return_value = db_client
    db_client.get_db_model = AsyncMock(return_value=db_model)
    monkeypatch.setattr(orchestrator_handler, "DatabaseClient", lambda _: db_client)
    water = MagicMock(side_effect=land_filter_error, return_value=True)
    monkeypatch.setattr(orchestrator_handler, "is_tile_over_water", water)
    titiler = MagicMock()
    titiler.get_bounds = AsyncMock(return_value=bounds)
    titiler.get_statistics = AsyncMock(return_value={})
    roda = SimpleNamespace(get_product_info=AsyncMock(return_value={}))

    result = await _orchestrate(
        OrchestratorInput(scene_id=S1_ID), TMS, titiler, roda, None
    )

    assert result.status != "Success"
    assert water.call_count == (1 if land_filter_error else 0)
    db_client.get_or_insert_sentinel1_grd.assert_not_called()


@pytest.mark.asyncio
async def test_footprint_split_at_the_antimeridian_is_stored_whole(monkeypatch):
    west, east = box(175.4, 61.1, 180.0, 62.9), box(-180.0, 61.1, -179.3, 62.5)
    scene_info = {
        "footprint": mapping(MultiPolygon([west, east])),
        "absoluteOrbitNumber": 49598,
        "mode": "IW",
        "polarization": "DV",
        "sciHubIngestion": "2023-07-26T20:28:27.549Z",
        "startTime": "2023-07-26T18:33:02",
        "stopTime": "2023-07-26T18:33:27",
    }
    insert = AsyncMock()
    monkeypatch.setattr(database_client, "get", AsyncMock(return_value=None))
    monkeypatch.setattr(database_client, "insert", insert)
    client = database_client.DatabaseClient(engine=None)
    client.session = None

    await client.get_or_insert_sentinel1_grd(S1_ID, scene_info, "url")

    footprint = to_shape(insert.call_args.kwargs["geometry"])
    assert footprint.geom_type == "Polygon"
    # Longitudes run past +180; PostGIS wraps them on the way into the geography column.
    assert footprint.bounds == pytest.approx((175.4, 61.1, 180.7, 62.9))
    assert footprint.area == pytest.approx(west.area + east.area)


def custom_response(url, data, timeout):
    data = json.loads(data)
    r = InferenceResult(tile_probs_b64=data["image"], bounds=data["bounds"])
    return httpx.Response(status_code=200, json=r.dict())


def make_http_status_error(status_code, url="https://example.test/masie.zip"):
    request = httpx.Request("GET", url)
    response = httpx.Response(status_code, request=request)
    return httpx.HTTPStatusError(
        f"HTTP {status_code} while fetching sea ice mask",
        request=request,
        response=response,
    )


def make_masie_gdf(geometry=box(-45.5, 74.5, -44.5, 75.5)):
    return gpd.GeoDataFrame({"geometry": [geometry]}, crs="EPSG:4326")


@pytest.mark.skip
@pytest.mark.asyncio
@patch.dict(
    os.environ,
    {
        "AUX_INFRA_DISTANCE": "https://storage.googleapis.com/ceruleanml/aux_datasets/infra_locations_01_cogeo.tiff",
        "INFERENCE_URL": "http://someurl.test",
    },
)
@patch.object(
    cerulean_cloud.cloud_run_orchestrator.clients.CloudRunInferenceClient,
    "get_tile_inference",
    mock_get_tile_inference,
)
async def test_orchestrator_live():
    payload = OrchestratorInput(
        scene_id=S1_ID
    )  # "S1A_IW_GRDH_1SDV_20201121T225759_20201121T225828_035353_04216C_62EA")
    titiler_client = TitilerClient(
        "https://0xshe4bmk8.execute-api.eu-central-1.amazonaws.com/"
    )
    roda_sentinelhub_client = RodaSentinelHubClient()
    engine = cerulean_cloud.database_client.get_engine()

    res = await _orchestrate(
        payload, TMS, titiler_client, roda_sentinelhub_client, engine
    )
    assert res.ntiles == 66
    assert res.noffsettiles == 84
    assert res.base_inference
    assert res.offset_inference

    with MemoryFile(b64decode(res.base_inference)) as memfile:
        with memfile.open() as dataset:
            np_img = dataset.read()
            with rasterio.open(
                "scratch/test_out_base.tiff", **dataset.profile, mode="w"
            ) as dst:
                dst.write(np_img)
                # 6 since class is 3 and conf is 3
            assert np_img.shape == (2, 3072, 5632)

    with MemoryFile(b64decode(res.offset_inference)) as memfile:
        with memfile.open() as dataset:
            np_img = dataset.read()
            with rasterio.open(
                "scratch/test_out_offset.tiff", **dataset.profile, mode="w"
            ) as dst:
                dst.write(np_img)
            assert np_img.shape == (2, 3584, 6144)


def test_make_cloud_log_url():
    start_time = datetime.strptime("2022-07-06 13:39:30.56396", "%Y-%m-%d %H:%M:%S.%f")
    res = make_cloud_log_url(
        "cerulean-cloud-test-cr-orchestrator", start_time, "cerulean-338116"
    )
    assert res == (
        "https://console.cloud.google.com/logs/query;query="
        "resource.type%20%3D%20%22cloud_run_revision%22%20resource.labels.service_name%20%3D%20%22cerulean-cloud-test-cr-orchestrator%22;"
        "timeRange=2022-07-06T13:39:30.563960Z%2F2022-07-06T13:41:30.563960Z;"
        "cursorTimestamp=2022-07-06T13:39:30.563960Z?"
        "project=cerulean-338116"
    )


def test_get_sea_ice_mask_returns_none_when_no_matching_file_exists(monkeypatch):
    requested_dates = []

    def fake_download(mask_date):
        requested_dates.append(mask_date)
        raise make_http_status_error(404)

    monkeypatch.setattr(orchestrator_handler, "download_sea_ice_gdf", fake_download)
    assert orchestrator_handler.get_sea_ice_mask(
        date(2026, 4, 1), earliest_supported_date=date(2026, 3, 31)
    ) == (None, None)
    assert requested_dates == [date(2026, 4, 1), date(2026, 3, 31)]


def test_get_sea_ice_mask_downloads_mask(monkeypatch):
    request_counter = {"count": 0}
    gdf = make_masie_gdf()

    def fake_download(mask_date):
        assert mask_date == date(2026, 4, 1)
        request_counter["count"] += 1
        return gdf

    monkeypatch.setattr(orchestrator_handler, "download_sea_ice_gdf", fake_download)
    sea_ice_mask, sea_ice_date = orchestrator_handler.get_sea_ice_mask(date(2026, 4, 1))

    assert len(sea_ice_mask) == 1
    assert sea_ice_date == date(2026, 4, 1)
    assert sea_ice_mask.crs.to_epsg() == 4326
    assert sea_ice_mask.total_bounds == pytest.approx(
        (-45.5, 74.5, -44.5, 75.5), abs=0.05
    )
    assert request_counter["count"] == 1


def test_get_sea_ice_mask_falls_back_to_previous_available_date(monkeypatch):
    requested_dates = []
    gdf = make_masie_gdf()

    def fake_download(mask_date):
        requested_dates.append(mask_date)
        if mask_date == date(2026, 4, 1):
            raise make_http_status_error(404)
        assert mask_date == date(2026, 3, 31)
        return gdf

    monkeypatch.setattr(orchestrator_handler, "download_sea_ice_gdf", fake_download)
    sea_ice_mask, sea_ice_date = orchestrator_handler.get_sea_ice_mask(
        date(2026, 4, 1), earliest_supported_date=date(2026, 3, 30)
    )

    assert len(sea_ice_mask) == 1
    assert sea_ice_date == date(2026, 3, 31)
    assert requested_dates == [date(2026, 4, 1), date(2026, 3, 31)]


def test_get_sea_ice_mask_raises_on_download_error(monkeypatch):
    def fake_download(mask_date):
        raise RuntimeError("boom")

    monkeypatch.setattr(orchestrator_handler, "download_sea_ice_gdf", fake_download)
    with pytest.raises(RuntimeError, match="boom"):
        orchestrator_handler.get_sea_ice_mask(date(2026, 4, 1))


def test_get_sea_ice_mask_retries_retryable_server_error_then_succeeds(monkeypatch):
    attempts = []
    sleep_calls = []
    jitter_args = []
    jitter_values = iter([0.05, 0.2])
    gdf = make_masie_gdf()

    def fake_download(mask_date):
        attempts.append(mask_date)
        if len(attempts) < 3:
            raise make_http_status_error(500)
        return gdf

    def fake_uniform(low, high):
        jitter_args.append((low, high))
        return next(jitter_values)

    monkeypatch.setattr(orchestrator_handler, "download_sea_ice_gdf", fake_download)
    monkeypatch.setattr(orchestrator_handler.random, "uniform", fake_uniform)
    monkeypatch.setattr(orchestrator_handler.time, "sleep", sleep_calls.append)

    sea_ice_mask, sea_ice_date = orchestrator_handler.get_sea_ice_mask(
        date(2026, 4, 1), max_attempts_per_date=3, retry_backoff_seconds=0.25
    )

    assert len(sea_ice_mask) == 1
    assert sea_ice_date == date(2026, 4, 1)
    assert attempts == [date(2026, 4, 1), date(2026, 4, 1), date(2026, 4, 1)]
    assert jitter_args == [(0, 0.25), (0, 0.5)]
    assert sleep_calls == [0.3, 0.7]


def test_get_sea_ice_mask_returns_none_after_persistent_retryable_server_errors(
    monkeypatch,
):
    attempts = []
    sleep_calls = []
    jitter_args = []
    jitter_values = iter([0.05, 0.2])

    def fake_download(mask_date):
        attempts.append(mask_date)
        raise make_http_status_error(500)

    def fake_uniform(low, high):
        jitter_args.append((low, high))
        return next(jitter_values)

    monkeypatch.setattr(orchestrator_handler, "download_sea_ice_gdf", fake_download)
    monkeypatch.setattr(orchestrator_handler.random, "uniform", fake_uniform)
    monkeypatch.setattr(orchestrator_handler.time, "sleep", sleep_calls.append)

    assert orchestrator_handler.get_sea_ice_mask(
        date(2026, 4, 1),
        earliest_supported_date=date(2026, 3, 31),
        max_attempts_per_date=3,
        retry_backoff_seconds=0.25,
    ) == (None, None)
    assert attempts == [date(2026, 4, 1), date(2026, 4, 1), date(2026, 4, 1)]
    assert jitter_args == [(0, 0.25), (0, 0.5)]
    assert sleep_calls == [0.3, 0.7]


def test_classify_geometry_background_mask_detects_sea_ice_when_land_clear():
    buffered_geometry = box(0, 0, 1, 1)
    land_mask_gdf = gpd.GeoDataFrame(geometry=[box(10, 10, 11, 11)], crs="EPSG:4326")
    sea_ice_mask_gdf = gpd.GeoDataFrame(
        geometry=[box(0.5, 0.5, 1.5, 1.5)], crs="EPSG:4326"
    )

    assert (
        classify_geometry_background_mask(
            buffered_geometry,
            sea_ice_mask_gdf=sea_ice_mask_gdf,
            land_mask_gdf=land_mask_gdf,
        )
        == "SEA_ICE"
    )


def test_classify_geometry_background_mask_prefers_land_over_sea_ice():
    buffered_geometry = box(0, 0, 1, 1)
    land_mask_gdf = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs="EPSG:4326")
    sea_ice_mask_gdf = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs="EPSG:4326")

    assert (
        classify_geometry_background_mask(
            buffered_geometry,
            sea_ice_mask_gdf=sea_ice_mask_gdf,
            land_mask_gdf=land_mask_gdf,
        )
        == "LAND"
    )


def test_classify_geometry_background_mask_handles_projected_sea_ice_mask():
    buffered_geometry = box(-160.2, 64.7, -159.8, 65.1)
    land_mask_gdf = gpd.GeoDataFrame(geometry=[box(10, 10, 11, 11)], crs="EPSG:4326")
    projected_mask = gpd.GeoDataFrame(
        geometry=[box(-2_000_000, 0, 0, 2_000_000)], crs="EPSG:3413"
    )

    naive_mask = projected_mask.to_crs("EPSG:4326")
    assert (
        classify_geometry_background_mask(
            buffered_geometry,
            sea_ice_mask_gdf=naive_mask,
            land_mask_gdf=land_mask_gdf,
        )
        == "SEA_ICE"
    )

    assert (
        classify_geometry_background_mask(
            buffered_geometry,
            sea_ice_mask_gdf=projected_mask,
            land_mask_gdf=land_mask_gdf,
        )
        is None
    )

    true_overlap_geometry = (
        gpd.GeoSeries([box(-1_800_000, 500_000, -1_700_000, 600_000)], crs="EPSG:3413")
        .to_crs("EPSG:4326")
        .iloc[0]
    )
    assert (
        classify_geometry_background_mask(
            true_overlap_geometry,
            sea_ice_mask_gdf=projected_mask,
            land_mask_gdf=land_mask_gdf,
        )
        == "SEA_ICE"
    )


class TestableBaseModel(BaseModel):
    # Assuming BaseModel can be instantiated or mocked as needed
    pass


@pytest.fixture
def base_model_instance():
    return TestableBaseModel(
        model_dict={"cls_map": {}, "thresholds": {"poly_nms_thresh": 0.5}}
    )


@pytest.fixture
def mock_feature_collection():
    """Creates a feature collection with features specifically placed to test varying NMS thresholds."""
    return geojson.FeatureCollection(
        features=[
            geojson.Feature(
                geometry=mapping(box(0, 0, 10, 10)),  # This feature is isolated.
                properties={"machine_confidence": 0.95, "inf_idx": 1},
            ),
            geojson.Feature(
                geometry=mapping(
                    box(10, 10, 20, 20)
                ),  # Touches the first at a corner (minimal overlap).
                properties={"machine_confidence": 0.90, "inf_idx": 1},
            ),
            geojson.Feature(
                geometry=mapping(
                    box(5, 5, 15, 15)
                ),  # Overlaps significantly with the second feature.
                properties={"machine_confidence": 0.85, "inf_idx": 2},
            ),
        ]
    )


def test_nms_feature_reduction_overlaps(base_model_instance, mock_feature_collection):
    """Test to ensure correct reduction of overlapping features with same inf_idx."""
    result = base_model_instance.nms_feature_reduction(
        mock_feature_collection, min_overlaps_to_keep=1
    )
    assert (
        len(result["features"]) == 3
    )  # Expecting one of the overlapping features to be removed


def test_nms_feature_reduction_no_overlap_retention(
    base_model_instance, mock_feature_collection
):
    """Test to ensure all non-overlapping features are retained."""
    result = base_model_instance.nms_feature_reduction(
        mock_feature_collection, min_overlaps_to_keep=0
    )
    assert len(result["features"]) == 3  # No overlaps, all should be retained


def test_nms_feature_reduction_varying_thresholds(
    base_model_instance, mock_feature_collection
):
    """Vary the NMS threshold to see effects on feature retention."""
    base_model_instance.model_dict["thresholds"]["poly_nms_thresh"] = 0.1
    result_low_thresh = base_model_instance.nms_feature_reduction(
        mock_feature_collection, min_overlaps_to_keep=1
    )
    assert (
        len(result_low_thresh["features"]) == 2
    )  # Lower threshold should retain more features

    base_model_instance.model_dict["thresholds"]["poly_nms_thresh"] = 0.9
    result_high_thresh = base_model_instance.nms_feature_reduction(
        mock_feature_collection, min_overlaps_to_keep=1
    )
    assert (
        len(result_high_thresh["features"]) == 3
    )  # Higher threshold should remove more features


def test_nms_feature_reduction_handles_invalid_geometry(base_model_instance):
    """Test how the function handles invalid geometries."""
    # Setting up the feature collection with one valid and one invalid geometry
    broken_feature = geojson.FeatureCollection(
        features=[
            geojson.Feature(
                geometry=mapping(
                    box(0, 0, 10, 10)
                ),  # Correctly create and map the geometry
                properties={"machine_confidence": 0.95, "inf_idx": 1},
            ),
            geojson.Feature(
                geometry=None,  # Intentionally invalid geometry to test error handling
                properties={"machine_confidence": 0.90, "inf_idx": 1},
            ),
        ]
    )

    # Execute the function with the broken features
    result = base_model_instance.nms_feature_reduction(broken_feature)

    # Check if the result contains only the valid feature
    assert len(result["features"]) == 1, "Should retain only one valid feature"
    assert result["features"][0]["properties"]["machine_confidence"] == 0.95, (
        "The retained feature should have a confidence of 0.95"
    )


def test_get_tag():
    repo = git.Repo(search_parent_directories=True)
    git_tag = next(
        (tag.name for tag in repo.tags if tag.commit == repo.head.commit), None
    )
    if git_tag:
        assert isinstance(git_tag, str)


def test_calculate_centerlines():
    # Define three polygons with varying aspect ratios:
    # 1. A square (aspect ratio 1:1)
    square = Polygon([(0, 0), (0, 200), (100, 200), (100, 0)])

    # 2. A moderate rectangle (aspect ratio ~4:1), placed to the right of the square with a gap
    rectangle = Polygon([(150, 0), (150, 50), (550, 50), (550, 0)])

    # 3. An elongated rectangle (aspect ratio ~100:1), placed further to the right with a gap
    elongated = Polygon([(600, 0), (600, 10), (610, 10), (610, 0)])

    # Combine the three polygons into a single MultiPolygon
    multi_poly = MultiPolygon([square, rectangle, elongated])

    # Create a GeoDataFrame with the MultiPolygon and assign a CRS in meters (EPSG:3857)
    gdf = gpd.GeoDataFrame({"geometry": [multi_poly]}, crs="EPSG:3857")

    # Set the close_buffer parameter used in calculate_centerlines.
    close_buffer = 40

    # Call calculate_centerlines with the prepared GeoDataFrame.
    centerlines_json, arf = calculate_centerlines(
        gdf, "EPSG:3857", close_buffer=close_buffer
    )

    # Ensure that the feature collection has features.
    assert "features" in centerlines_json
    features = centerlines_json["features"]

    # Check that at least one feature was created.
    assert len(features) >= 1, "No centerline features were created."

    # Extract LineString geometries and verify they are indeed LineStrings.
    line_strings = []
    for feat in features:
        geom_type = feat["geometry"]["type"]
        coords = feat["geometry"]["coordinates"]
        assert geom_type == "LineString", "Geometry is not a LineString."
        line = LineString(coords)
        line_strings.append(line)

    # Optionally, check that the resulting GeoDataFrame (if converted back) is non-empty
    centerline_gdf = gpd.GeoDataFrame(
        {"geometry": line_strings}, crs="EPSG:4326"
    ).to_crs("EPSG:3857")
    assert not centerline_gdf.empty, "The centerline GeoDataFrame is empty."

    # Check that the aspect ratio factor is approximately equal to the expected value.
    # The expected value here is from your sample output. Allow a small tolerance.
    expected_arf = 0.50862
    assert math.isclose(arf, expected_arf, rel_tol=1e-4), (
        f"Aspect ratio factor {arf} differs from expected {expected_arf}."
    )

    # (Optional) Uncomment to see a plot when running the test locally.
    # fig, ax = plt.subplots(figsize=(10, 6))
    # self.gdf.boundary.plot(ax=ax, color='blue', linewidth=1.5, label='Original Polygons')
    # centerline_gdf.plot(ax=ax, color='red', linewidth=2, label='centerline Geometry')
    # ax.set_title("Original Polygons and Calculated centerline")
    # ax.legend()
    # plt.show()


@pytest.mark.asyncio
async def test_database_engine_is_disposed_after_an_error(monkeypatch):
    engine = MagicMock(dispose=AsyncMock())
    monkeypatch.setattr(orchestrator_handler, "get_engine", lambda db_url: engine)
    dependency = orchestrator_handler.get_database_engine()
    assert await dependency.__anext__() is engine
    with pytest.raises(RuntimeError):
        await dependency.athrow(RuntimeError())
    engine.dispose.assert_awaited_once()
