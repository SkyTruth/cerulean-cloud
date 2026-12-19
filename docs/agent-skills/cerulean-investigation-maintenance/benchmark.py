"""Time v2 HTTP pages on TEST or STAGING. Run sequentially against stable data."""

import argparse
import math
import statistics
import time

import httpx
from check_contract import ENVIRONMENTS, UTM

REGION = {
    "bbox": "11,36,20,43",
    "datetime": "2025-05-01T00:00:00Z/2025-05-08T00:00:00Z",
}


def benchmark(client, depth, runs):
    def probe(label, **params):
        times = []
        previous = None
        for trial in range(runs + 1):  # Discard one warm-up per case.
            start = time.perf_counter()
            response = client.get(path, params={**UTM, "f": "geojson", **params})
            times.append(1000 * (time.perf_counter() - start))
            response.raise_for_status()
            data = response.json()
            ids = [f["id"] for f in data["features"]]
            if (data["numberMatched"] is not None) != (params.get("count") == "exact"):
                raise ValueError(f"Unexpected count mode on {path}")
            if not ids or ids != sorted(set(ids)) or len(ids) != data["numberReturned"]:
                raise ValueError(f"Empty or inconsistent page for {label}")
            if trial and ids != previous:
                raise ValueError(f"IDs changed during {label}")
            previous = ids
        warm = sorted(times[1:])
        print(
            collection,
            label,
            len(ids),
            response.num_bytes_downloaded,
            round(statistics.median(warm), 1),
            round(warm[math.ceil(0.95 * runs) - 1], 1),
        )
        return ids

    print("collection case rows wire_bytes median_ms p95_ms")
    for collection in ("raw_detections", "curated_slicks"):
        path = f"api.{collection}/items"
        probe("first10", limit=10)
        probe("first100", limit=100)
        # Locate the boundary once, outside the timed page requests.
        for label, skip, scope in (("regional", 1, REGION), ("global", depth, {})):
            lean = {"properties": "id", "bbox-only": "true", "f": "geojson"}
            boundary = client.get(
                path, params={**UTM, **scope, **lean, "limit": 1, "offset": skip - 1}
            )
            boundary.raise_for_status()
            if "next" not in boundary.links:
                if any(link["rel"] == "next" for link in boundary.json()["links"]):
                    raise ValueError("Missing HTTP next link")
                print(collection, label, "skipped, insufficient matches at depth", skip)
                continue
            cursor = httpx.URL(boundary.links["next"]["url"]).params["cursor"]
            page = probe(label + "_cursor", limit=100, cursor=cursor, **scope)
            if scope and page != probe(
                label + "_exact", limit=100, count="exact", offset=skip, **scope
            ):
                raise ValueError("Exact count changed page IDs")
            if page != probe(label + "_offset", limit=100, offset=skip, **scope):
                raise ValueError("Offset and cursor IDs differ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", choices=("test", "staging"), required=True)
    parser.add_argument("--depth", type=int, default=10000)
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()
    if min(args.runs, args.depth) < 1:
        parser.error("Use positive runs and depth")
    with httpx.Client(
        base_url=ENVIRONMENTS[args.environment] + "/collections/", timeout=30
    ) as session:
        benchmark(session, args.depth, args.runs)
