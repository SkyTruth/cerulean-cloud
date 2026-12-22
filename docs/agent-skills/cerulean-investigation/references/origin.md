# Possible origins and public matches in API v2

A **possible origin** is a derived interpretation. A candidate record does not establish a discharge or responsibility. Keep the [evidence rules](../SKILL.md#evidence-rules) with the analysis.

## Start with human review

Use `classification` from `api.curated_slicks`, with `classification_name` and `reviewed_at` for context. The latest human review takes precedence over a candidate estimate.

| Human code | Possible origin |
|---|---|
| `VESSEL`, `OLD_VESSEL`, `REC_VESSEL` or `COIN_VESSEL` | Vessel |
| `INFRA` | Infrastructure |
| `ANTHRO`, `AMBIGUOUS` or null | Check `vessel_analysis`, assess public candidates and keep the original review status |

Human `NATURAL` reviews are available in raw detections and excluded from curated slicks. A candidate with `source_type=NATURAL` is a separate hypothesis about a source. A candidate estimate cannot turn ambiguous imagery into human-classified apparent oil. A Vessel review cannot distinguish AIS support from DARK support. Review of a detection and verification of an individual association answer different questions.

## Check the vessel comparison

Infrastructure matching runs right after detection. Vessels and dark vessels are compared days later, and never for very compact slicks. [`vessel_analysis`](api.md#vessel-comparison) on the slick records this. Use it before naming an origin from candidates.

| `vessel_analysis` | What candidates can support |
|---|---|
| `complete` | Any label in step 3 below. An empty list means that no candidate matched. |
| `skipped` or `not_recorded` | `Vessel` when a vessel is the only type, or `Uncertain` for several types. Everything else is `Unknown`, with the reason that vessels were not compared. |

Without a finished comparison, never label a slick `Infrastructure`, `Dark` or `Natural` from its candidates, and never report that no vessel was nearby. Still list the infrastructure match as a lead. Recheck `not_recorded` slicks later. A `skipped` slick stays skipped.

## Compare every public type

1. Retrieve the whole screened population for the area and acquisition interval. Retrieve its `api.source_associations` by `slick_id` in batches, without restricting type or rank. Reconcile each collection’s unique `id` values to its own `numberMatched`. For each slick, check the pair count against `source_count` and compare each pair’s full `updated_at` to the slick’s. If a timestamp is missing or differs, refresh both inputs. A rescore can change the evidence without changing the count.
2. List every verified pair and its score, including zero, negative and missing scores. Separately list distinct types with `source_score > 0` across all ranks. Several MMSIs still represent one type.
3. When there is no specific human origin, combine the types in both lists. Label one type with its name, several `Uncertain`, and none `Unknown`, within the limits set by `vessel_analysis` above. For example, a positive DARK match and a verified infrastructure match with a negative score give `Uncertain`.
4. Report unique detections, split human and candidate bases, and keep one visible type separate from several visible types. For example, report “eight detections with positive public vessel matches, three of which also had infrastructure matches.” Do not sum overlapping type groups.

**DARK matches are anonymous.** Use `source_type=DARK` on associations to find radar detections without a confident AIS match. For counts of positive support, compare all positive-scoring types per slick and count unique slicks. A slick can have DARK as its only positive type and still have an uncertain origin. DARK IDs encode estimated length. A repeated ID cannot link a vessel across detections or establish concealment.

## Runnable example

Save the two batch responses from the [API recipes](api.md#recipes) with `count=exact`. This local example expects one complete page per input and all visible associations. For larger analyses reconcile all pages and batches before grouping. It stops on mismatches so a partial response cannot become a false unknown.

```sh
python3 - <<'PY'
import json
from collections import defaultdict
from pathlib import Path

def complete(filename):
    data = json.loads(Path(filename).read_text())
    rows = [f["properties"] for f in data["features"]]
    ids = {row["id"] for row in rows}
    if not len(ids) == len(rows) == data["numberReturned"] == data["numberMatched"]:
        raise SystemExit(f"Incomplete or duplicate response in {filename}")
    return rows

slicks = complete("origin-slicks.geojson")
matches = complete("origin-candidates.geojson")
population = {s["id"] for s in slicks}
by_slick = defaultdict(list)
for pair in matches:
    if pair["slick_id"] not in population:
        raise SystemExit("Candidate outside the retrieved population")
    by_slick[pair["slick_id"]].append(pair)

labels = {"VESSEL": "Vessel", "INFRA": "Infrastructure"}
human = {**labels, **dict.fromkeys(["OLD_VESSEL", "REC_VESSEL", "COIN_VESSEL"], "Vessel")}
labels.update(DARK="Dark", NATURAL="Natural")
estimates = []
for slick in slicks:
    pairs = by_slick[slick["id"]]
    if len(pairs) != slick["source_count"]:
        raise SystemExit("Public matches differ from source_count. Refresh both inputs.")
    if any(not p.get("updated_at") or p["updated_at"] != slick.get("updated_at") for p in pairs):
        raise SystemExit("Missing or inconsistent updated_at. Refresh both inputs.")
    types = sorted({p["source_type"] for p in pairs
                    if p["source_score"] is not None and p["source_score"] > 0})
    verified = [{k: p.get(k) for k in ("id", "source_type", "source_ext_id", "source_score")}
                for p in pairs if p.get("source_verified") is True]
    leads = sorted(set(types) | {p["source_type"] for p in verified})
    review = slick["classification"]
    compared = slick["vessel_analysis"] == "complete"
    if review in human:
        origin, basis = human[review], "human_review"
    elif len(leads) > 1:
        origin, basis = "Uncertain", "multiple_public_types"
    elif not compared and leads != ["VESSEL"]:
        origin, basis = "Unknown", "vessels_not_compared"
    elif leads:
        origin, basis = labels[leads[0]], "one_public_type"
    else:
        origin, basis = "Unknown", "no_public_match"
    estimates.append({
        "slick_id": slick["id"], "classification": review,
        "vessel_analysis": slick["vessel_analysis"],
        "possible_origin": origin, "basis": basis, "positive_public_types": types,
        "verified_matches": verified, "public_match_ids": [p["id"] for p in pairs],
    })
Path("origin-estimates.json").write_text(json.dumps(estimates, indent=2) + "\n")
print(f"{len(estimates)} detections, {len(matches)} public matches")
PY
```

Record the time, scope, `vessel_analysis`, positive types, pair IDs, verification state and scores alongside derived results. Recompute when `updated_at` changes. It advances after a review, a rescore or a finished vessel comparison. Follow the [refresh guidance](api.md#refreshes) to avoid retaining associations that have disappeared.
