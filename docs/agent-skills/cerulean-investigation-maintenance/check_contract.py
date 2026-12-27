#!/usr/bin/env python3
"""Check the deployed v1 and v2 API contract without pinning mutable detections."""

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ENVIRONMENTS = {
    "test": "https://cerulean-cloud-test-cr-tipg-734798842681.europe-west1.run.app",
    "staging": "https://cerulean-cloud-staging-cr-tipg-734798842681.europe-west1.run.app",
    "production": "https://api.cerulean.skytruth.org",
}
EXPECTED = json.loads(Path(__file__).with_name("expected_contract.json").read_text())
UTM = {"utm_medium": "agentic", "utm_source": "skytruth-contract-check"}
# Small, so that the sampled TEST database still fills several pages.
PAGE = 10
# The screen documented for public.slick_plus in references/legacy-v1.md.
V1_SCREEN = (
    "max_source_collated_score > 0 OR "
    "(max_source_collated_score IS NULL AND slick_confidence > 0.8)"
)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def send(url, body=None):
    """GET a URL, or POST a body. Return the status, the JSON and the next link."""
    request = urllib.request.Request(
        url,
        data=None if body is None else json.dumps(body).encode(),
        headers={
            "User-Agent": "cerulean-investigation-contract-check",
            "Content-Type": "application/json",
        },
    )
    time.sleep(0.2)
    try:
        with urllib.request.build_opener(NoRedirect).open(
            request, timeout=60
        ) as response:
            links = ", ".join(response.headers.get_all("Link", []))
            following = re.search(r'<([^>]*)>; rel="next"', links)
            return response.status, json.load(response), following and following[1]
    except urllib.error.HTTPError as error:
        return error.code, {}, None


def address(api, path, **params):
    return api + path + "?" + urllib.parse.urlencode({**UTM, **params})


def fetch(url, body=None):
    status, data, following = send(url, body)
    if status != 200:
        raise ValueError(f"HTTP {status} from {url}")
    return data, following


def get(api, path="", **params):
    return fetch(address(api, path, **params))[0]


def check(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, got {actual!r}")
    print(f"PASS  {label}")


def items(api, collection, **params):
    records = {}
    total = None
    for _ in range(40):
        data = get(
            api,
            f"/api.{collection}/items",
            f="geojson",
            count="exact",
            sortby="id",
            limit=PAGE,
            offset=len(records),
            **params,
        )
        features = data["features"]
        check(f"{collection} page size", data["numberReturned"], len(features))
        if total is None:
            total = data["numberMatched"]
        check(f"{collection} stable total", data["numberMatched"], total)
        for feature in features:
            if feature["id"] in records:
                raise ValueError(f"{collection} repeated ID while paging")
            records[feature["id"]] = feature["properties"]
        if len(records) == total:
            return list(records.values())
        if not features or len(records) > total:
            raise ValueError(f"{collection} incomplete or inconsistent response")
    raise ValueError(f"{collection} exceeded 40 pages. Narrow the sample.")


def check_v1(api, **scope):
    """Run the documented v1 screen. Saved v1 queries depend on these fields."""
    data = get(
        api,
        "/public.slick_plus/items",
        filter=V1_SCREEN,
        f="geojson",
        sortby="id",
        limit=PAGE,
        **{"bbox-only": "true"},
        **scope,
    )
    rows = [feature["properties"] for feature in data["features"]]
    check("v1 total", isinstance(data["numberMatched"], int), True)
    check("v1 screen returns detections", bool(rows), True)
    scores = [(r["max_source_collated_score"], r["slick_confidence"]) for r in rows]
    check(
        "v1 screen",
        all(s > 0 if s is not None else c > 0.8 for s, c in scores),
        True,
    )


def check_requests(api, slick, parents):
    """Exercise the paging, search and filter behavior that the guides describe."""
    path = "/api.raw_detections/items"
    query = {"f": "geojson", "sortby": "id", "limit": PAGE, "properties": "id"}
    query["bbox-only"] = "true"
    first, following = fetch(address(api, path, **query))
    check("next link has a cursor", "cursor=" in (following or ""), True)
    second = [f["id"] for f in fetch(following)[0]["features"]]
    check(
        "cursor repeats no IDs", {f["id"] for f in first["features"]} & {*second}, set()
    )
    skipped = get(api, path, **query, offset=PAGE)["features"]
    check("cursor page equals offset page", second, [f["id"] for f in skipped])

    # Slicks from the same image share a timestamp. Resolve ties by ID.
    query = {
        "f": "geojson",
        "sortby": "slick_timestamp",
        "limit": PAGE,
        "bbox-only": "true",
    }
    first, following = fetch(address(api, "/api.curated_slicks/items", **query))
    check("tied sort has an offset link", "offset=" in (following or ""), True)
    rows = first["features"] + fetch(following)[0]["features"]
    order = [(f["properties"]["slick_timestamp"], f["id"]) for f in rows]
    check("tied pages repeat no IDs", order, sorted(set(order)))

    instant = slick["properties"]["slick_timestamp"].replace("+00:00", "Z")
    body = {"intersects": slick["geometry"], "datetime": instant, "limit": PAGE}
    found, _ = fetch(address(api, "/api.curated_slicks/search"), body)
    check("polygon search", slick["id"] in [f["id"] for f in found["features"]], True)

    path = "/api.curated_slicks/items"
    exact = {"ids": slick["id"], "filter": f"slick_timestamp = TIMESTAMP('{instant}')"}
    found = get(api, path, f="geojson", **exact)["features"]
    check("timestamp filter", [f["id"] for f in found], [slick["id"]])
    status, _, _ = send(address(api, path, not_a_field="1", limit=1))
    check("unknown parameter status", status, 422)
    children = items(api, "classification_catalog", filter="parent_id IS NOT NULL")
    check(
        "null filter",
        {row["id"] for row in children},
        {code for code, parent in parents.items() if parent is not None},
    )


def check_areas(api, slick):
    versions = {t["id"]: t["area_version"] for t in items(api, "area_type_catalog")}
    check("private areas excluded", "USER" in versions, False)
    if not versions:
        check("no unpublished areas", items(api, "area_catalog"), [])
        check("no unpublished associations", items(api, "area_associations"), [])
        check("named areas unavailable", slick["area_ids"], None)
        status, _, _ = send(
            address(api, "/api.curated_slicks/items", area_id="MPA:2628")
        )
        check("unavailable area filter", status, 422)
        return
    check("published area types", set(slick["area_ids"]), set(versions))
    links = get(api, "/api.area_associations/items", f="geojson", limit=1)["features"]
    if not links:
        print("No public area matches in this sample.")
        return
    link = links[0]["properties"]
    check("published area version", link["area_version"], versions[link["area_type"]])
    # Digits alone target provider IDs, even when the area's name is numeric.
    name = (link["area_name"] or "").strip()
    search = {"q": name} if name and not name.isdecimal() else {}
    areas = items(api, "area_catalog", ids=link["area_id"], **search)
    check("area lookup", [a["id"] for a in areas], [link["area_id"]])
    hits = items(api, "curated_slicks", area_id=link["area_id"], ids=link["slick_id"])
    check("slick by area", [s["id"] for s in hits], [link["slick_id"]])
    check(
        "area summary", link["area_id"] in hits[0]["area_ids"][link["area_type"]], True
    )


def main(environment):
    api = ENVIRONMENTS[environment] + "/collections"
    print(f"Checking {environment.upper()} at {api}")
    listed = sorted(item["id"] for item in get(api, f="json", limit=100)["collections"])
    expected = EXPECTED["collections"]
    if listed != expected:
        raise ValueError(
            f"Missing collections {sorted(set(expected) - set(listed))}, "
            f"unexpected collections {sorted(set(listed) - set(expected))}. "
            f"Received {len(listed)} of {len(expected)} expected entries."
        )
    for name, columns in EXPECTED["queryables"].items():
        if name.startswith("api.") and {"count", "cursor"}.intersection(columns):
            raise ValueError(f"{name} shadows a pagination parameter")
        actual = get(api, f"/{name}/queryables")["properties"]
        check(name, sorted(actual), columns)
        if name.startswith("api."):
            path = f"/{name}/items"
            found = get(api, path, f="geojson", limit=1)["features"]
            if not found and name.startswith("api.area_"):
                continue  # Check unpublished types and zero matches separately.
            check(f"{name} returns an item", len(found), 1)
            key = found[0]["id"]
            item = get(api, f"{path}/{urllib.parse.quote(str(key))}", f="geojson")
            check(f"{name} item", item["id"], key)
            fields = sorted({*columns} - {"geometry"})
            check(f"{name} item fields", sorted(item["properties"]), fields)

    codes = {r["id"] for r in items(api, "source_type_catalog")}
    check("public types", codes, {"VESSEL", "NATURAL", "INFRA", "DARK"})
    parents = {r["id"]: r["parent_id"] for r in items(api, "classification_catalog")}
    check("documented review codes", {*EXPECTED["review_codes"]} - {*parents}, set())
    anthro = {
        r["id"] for r in items(api, "classification_catalog", classification="ANTHRO")
    }

    if environment != "test":
        scope = {"datetime": "2025-05-01T00:00:00Z/2025-05-08T00:00:00Z"}
        selection = {"bbox": "11,36,20,43", **scope}
        check_v1(api, **selection)
    else:
        # Isolated TEST samples runs across dates.
        page = get(
            api,
            "/api.source_associations/items",
            f="geojson",
            limit=100,
            sortby="id",
            properties="id,slick_id,scene_id,source_type,source_ext_id",
            **{"geom-column": "none"},
        )
        matches = (f["properties"] for f in page["features"])
        slick_id = next(
            (
                m["slick_id"]
                for m in matches
                if m["scene_id"] and m["source_type"] != "DARK" and m["source_ext_id"]
            ),
            None,
        )
        if slick_id is None:
            raise ValueError(
                "No identifiable source with a scene in the first 100 matches. Check the sample."
            )
        selection = {"ids": slick_id}
        scope = {"slick_id": slick_id}
        check_v1(api)
    slicks = items(api, "curated_slicks", **selection, **{"bbox-only": "true"})
    if not slicks:
        raise ValueError("No sample detections to verify. Review the example window.")
    first = get(
        api,
        "/api.curated_slicks/items",
        f="geojson",
        limit=1,
        **selection,
        **{"bbox-only": "true"},
    )
    check("default skips count", first["numberMatched"], None)
    check("same first curated ID", first["features"][0]["id"], slicks[0]["id"])
    check_requests(api, first["features"][0], parents)
    check_areas(api, slicks[0])
    raw, pairs = [], []
    for start in range(0, len(slicks), 100):
        ids = ",".join(str(s["id"]) for s in slicks[start : start + 100])
        raw.extend(items(api, "raw_detections", ids=ids, **{"geom-column": "none"}))
        pairs.extend(
            items(
                api,
                "source_associations",
                filter=f"slick_id IN ({ids})",
                **{"geom-column": "none"},
            )
        )
    check(
        "curated IDs retained",
        sorted(s["id"] for s in raw),
        sorted(s["id"] for s in slicks),
    )
    check(
        "curated membership",
        all(
            s["active"] and s["is_curated"] and s["curation_exclusion_reason"] is None
            for s in raw
        ),
        True,
    )
    check("detection update times", all(s["updated_at"] for s in raw), True)

    def summaries(records):
        keys = (
            "updated_at vessel_analysis source_count verified_source_count source_ids"
        )
        return {row["id"]: tuple(row[key] for key in keys.split()) for row in records}

    check("raw and curated summaries", summaries(raw), summaries(slicks))
    # Query one known scene without assuming the size of a full week's inventory.
    scene = next((s["scene_id"] for s in slicks if s["scene_id"]), None)
    if not scene:
        raise ValueError("No linked scene in the sample window.")
    inventory = items(api, "scene_inventory", scene_id=scene, **{"geom-column": "none"})
    check("one row per recorded scene", [s["scene_id"] for s in inventory], [scene])
    attempt = inventory[0]
    refreshed = items(
        api,
        "scene_inventory",
        ids=attempt["id"],
        datetime=attempt["updated_at"],
        **{"datetime-column": "updated_at", "geom-column": "none"},
    )
    check("scene lookup by update time", [s["id"] for s in refreshed], [attempt["id"]])
    check(
        "counts available together",
        attempt["raw_detection_count"] is not None,
        attempt["curated_slick_count"] is not None,
    )
    if attempt["raw_detection_count"] is not None:
        check(
            "scene counts",
            0 <= attempt["curated_slick_count"] <= attempt["raw_detection_count"],
            True,
        )
        total = get(
            api,
            "/api.curated_slicks/items",
            scene_id=scene,
            f="geojson",
            count="exact",
            properties="id",
            limit=1,
            **{"geom-column": "none"},
        )["numberMatched"]
        check("curated rows for scene", total, attempt["curated_slick_count"])
    dark = get(
        api,
        "/api.source_associations/items",
        source_type="DARK",
        f="geojson",
        limit=1,
        **{"geom-column": "none"},
    )["features"]
    if dark:
        match = dark[0]["properties"]
        check(
            "DARK ID without a profile",
            (match["source_type"], bool(match["source_ext_id"]), match["source_url"]),
            ("DARK", True, None),
        )
        (parent,) = items(
            api,
            "curated_slicks",
            ids=match["slick_id"],
            properties="source_ids,source_count",
        )
        check(
            "DARK in source IDs",
            match["source_ext_id"] in parent["source_ids"]["DARK"],
            True,
        )
        check(
            "DARK summary count",
            sum(map(len, parent["source_ids"].values())),
            parent["source_count"],
        )
    else:
        print("SKIP  No DARK association available to verify its ID.")
    for slick in slicks:
        related = [m for m in pairs if m["slick_id"] == slick["id"]]
        # Natural seeps are public matches, but the screen ignores them.
        screened = [m for m in related if m["source_type"] != "NATURAL"]
        best = slick["max_source_score"]
        passes_score = any(m["source_verified"] for m in screened) or (
            best > 0
            if best is not None
            else (slick["geometric_slick_potential"] or 0) > 0.8
        )
        review = slick["classification"]
        check(
            f"review, verified match or score qualifies {slick['id']}",
            review in anthro or (review in (None, "AMBIGUOUS") and passes_score),
            True,
        )
        positive = [m["source_score"] for m in screened if (m["source_score"] or 0) > 0]
        check(
            "best source score",
            max(positive, default=None),
            best if (best or 0) > 0 else None,
        )
        analysis = slick["vessel_analysis"]
        check(
            "vessel analysis",
            analysis in ("complete", "not_recorded")
            or (analysis == "skipped" and slick["aspect_ratio_factor"] <= 0.35),
            True,
        )
        check("public identifiers", set(slick["source_ids"]) <= codes, True)
        check(f"public count {slick['id']}", len(related), slick["source_count"])
        check(
            "all public IDs",
            sorted(
                (code, key)
                for code, keys in slick["source_ids"].items()
                for key in keys
            ),
            sorted((m["source_type"], m["source_ext_id"]) for m in related),
        )
        check(
            "shared update time",
            all(m["updated_at"] == slick["updated_at"] for m in related),
            True,
        )
        check(
            "verified count",
            slick["verified_source_count"],
            sum(m["source_verified"] is True for m in related)
            if slick["reviewed_at"] is not None
            else None,
        )
    for match in pairs:
        check(
            "candidate inclusion",
            match["source_verified"] is True or (match["source_score"] or 0) > 0,
            True,
        )
        check("visible type", match["source_type"] in codes, True)
        check("text identifier", isinstance(match["source_ext_id"], str), True)
        if match["source_type"] == "DARK":
            check("no DARK profile", match["source_url"], None)
    pairs = [m for m in pairs if m["source_type"] != "DARK" and m["source_ext_id"]]
    if not pairs:
        raise ValueError("No identifiable matches to check. Review the example window.")
    candidate = next((m for m in pairs if m["source_type"] == "VESSEL"), pairs[0])
    source = {key: candidate[key] for key in ("source_type", "source_ext_id")}
    by_source = items(
        api,
        "source_associations",
        **source,
        **scope,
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
    linked = items(api, "curated_slicks", **source, **selection, properties="id")
    scoped_ids = {s["id"] for s in slicks}
    check(
        "one curated slick per distinct linked detection",
        [s["id"] for s in linked],
        sorted(scoped_ids & {m["slick_id"] for m in by_source}),
    )
    print(
        "MANUAL Verify map filters, attribution and imagery links in references/computer-use.md."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--environment",
        choices=ENVIRONMENTS,
        default="production",
        help="Deployment to check (default: production).",
    )
    try:
        main(parser.parse_args().environment)
    except (OSError, ValueError, KeyError, TypeError) as error:
        sys.exit(f"Contract check failed: {error}")
