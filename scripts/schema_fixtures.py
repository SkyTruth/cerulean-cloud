"""Small offline inputs for the three historical AOI imports."""

import httpx

DATASETS = {
    "EEZ_and_HighSeas_20230410_split.geojson",
    "World_Seas_IHO_v3.deleteholes.simplify.repair3.caspian.geojson",
    "mpa_all_deleteholes_simplify_repair1.geojson",
}


def aoi_fixture(url):
    filename = url.removeprefix(
        "https://storage.googleapis.com/ceruleanml/aux_datasets/"
    )
    if filename not in DATASETS:
        raise ValueError(f"No local migration fixture for {url}")
    geojson = """{"type":"FeatureCollection","features":[{"type":"Feature",
      "properties":{"GEONAME":"Test","MRGID":123,"SOVEREIGN1":"Testland","SOVEREIGN2":null,
        "NAME":"Test","WDPAID":1,"DESIG":"test","DESIG_TYPE":"test","STATUS_YR":2020,
        "MANG_AUTH":"test","PARENT_ISO":"TST"},
      "geometry":{"type":"Polygon","coordinates":[[[-1,-1],[-1,1],[1,1],[1,-1],[-1,-1]]]}}]}"""
    return httpx.Response(200, text=geojson)
