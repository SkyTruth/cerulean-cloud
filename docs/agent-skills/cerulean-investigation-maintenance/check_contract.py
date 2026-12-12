#!/usr/bin/env python3
"""Check the deployed public v2 skill contract without pinning mutable detections."""

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.cerulean.skytruth.org/collections"
EXPECTED = json.loads(Path(__file__).with_name("expected_contract.json").read_text())
UTM = {"utm_medium": "agentic", "utm_source": "skytruth-contract-check"}


def get(path="", **params):
    url = API + path + "?" + urllib.parse.urlencode({**UTM, **params})
    request = urllib.request.Request(
        url, headers={"User-Agent": "cerulean-investigation-contract-check"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        result = json.load(response)
    time.sleep(1)
    return result


def check(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, got {actual!r}")
    print(f"PASS  {label}")


def items(collection, **params):
    data = get(
        f"/api.{collection}/items", f="geojson", sortby="id", limit=100, **params
    )
    features = data["features"]
    check(f"{collection} page size", data["numberReturned"], len(features))
    check(f"{collection} complete sample", data["numberMatched"], len(features))
    check(f"{collection} unique IDs", len({f["id"] for f in features}), len(features))
    return [f["properties"] for f in features]


def main():
    listed = sorted(item["id"] for item in get(f="json")["collections"])
    check("deployed collections", listed, EXPECTED["collections"])
    for name, columns in EXPECTED["queryables"].items():
        actual = get(f"/{name}/queryables")["properties"]
        check(name, sorted(actual), columns)

    codes = {r["id"] for r in items("source_type_catalog")}
    check("public types", codes, {"VESSEL", "NATURAL", "INFRA"})
    classes = {r["id"] for r in items("classification_catalog")}
    check("documented review codes", set(EXPECTED["review_codes"]) - classes, set())

    window = "2025-05-01T00:00:00Z/2025-05-08T00:00:00Z"
    slicks = items(
        "curated_slicks", bbox="11,36,20,43", datetime=window, **{"bbox-only": "true"}
    )
    if not slicks:
        raise ValueError("No sample detections to verify. Review the example window.")
    for slick in slicks:
        best = slick["max_source_score"]
        passes = (
            best > 0 if best is not None else (slick["slick_confidence"] or 0) > 0.8
        )
        check(f"score gate {slick['id']}", passes, True)
        check("public identifiers", set(slick["source_ids"]) <= codes, True)
    ids = ",".join(str(s["id"]) for s in slicks)
    raw = items("raw_detections", ids=ids, **{"geom-column": "none"})
    check(
        "curated IDs retained",
        sorted(s["id"] for s in raw),
        sorted(s["id"] for s in slicks),
    )
    check(
        "curated membership",
        all(
            s["active"] and s["is_curated"] and s["exclusion_reason"] is None
            for s in raw
        ),
        True,
    )
    # Query one known scene without assuming the size of a full week's inventory.
    scene = next((s["scene_id"] for s in slicks if s["scene_id"]), None)
    if not scene:
        raise ValueError("No linked scene in the sample window.")
    inventory = items("scene_inventory", scene_id=scene, **{"geom-column": "none"})
    check("one row per recorded scene", [s["scene_id"] for s in inventory], [scene])
    attempt = inventory[0]
    check(
        "count requires successful processing",
        attempt["detection_count"] is not None,
        attempt["processing_status"] == "succeeded",
    )
    pairs = items(
        "source_associations",
        filter=f"slick_id IN ({ids})",
        datetime=window,
        **{"geom-column": "none"},
    )
    for slick in slicks:
        related = [m for m in pairs if m["slick_id"] == slick["id"]]
        check(f"public count {slick['id']}", len(related), slick["source_count"])
        check(
            "verified count",
            sum(m["source_verified"] is True for m in related),
            slick["verified_source_count"],
        )
    for match in pairs:
        check(
            "candidate inclusion",
            match["source_verified"] is True or (match["source_score"] or 0) > 0,
            True,
        )
        check("visible type", match["source_type"] in codes, True)
        check("text identifier", isinstance(match["source_ext_id"], str), True)
    if not pairs:
        raise ValueError("No visible matches to check. Review the example window.")
    candidate = next((m for m in pairs if m["source_type"] == "VESSEL"), pairs[0])
    by_source = items(
        "source_associations",
        source_type=candidate["source_type"],
        source_ext_id=candidate["source_ext_id"],
        datetime=window,
        **{"geom-column": "none"},
    )
    check(
        "paired lookup includes sample",
        candidate["id"] in {m["id"] for m in by_source},
        True,
    )
    for m in by_source:
        check(
            "paired lookup",
            (m["source_type"], m["source_ext_id"]),
            (candidate["source_type"], candidate["source_ext_id"]),
        )
    print(
        "MANUAL Verify map filters, attribution and imagery links in references/computer-use.md."
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as error:
        sys.exit(f"Contract check failed: {error}")
