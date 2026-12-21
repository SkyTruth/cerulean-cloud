# Possible origins and public matches in API v2

A **possible origin** is a derived interpretation. A candidate record does not establish a discharge or responsibility. Keep the [evidence rules](../SKILL.md#evidence-rules) with the analysis.

## Start with human review

Use `classification` from `api.curated_slicks`, with `classification_name` and `reviewed_at` for context. The latest human review takes precedence over a candidate estimate.

| Human code | Possible origin |
|---|---|
| `VESSEL`, `OLD_VESSEL`, `REC_VESSEL` or `COIN_VESSEL` | Vessel |
| `INFRA` | Infrastructure |
| `ANTHRO`, `AMBIGUOUS` or null | Assess public candidates and keep the original review status |

Human `NATURAL` reviews are available in raw detections and excluded from curated slicks. A candidate with `source_type=NATURAL` is a separate hypothesis about a source. A candidate estimate cannot turn ambiguous imagery into human-classified apparent oil. A Vessel review cannot distinguish AIS support from DARK support. Review of a detection and verification of an individual association answer different questions.

## Compare every public type

1. Retrieve the whole screened population for the area and acquisition interval. Save detection `id` and `source_count`. Retrieve its `api.source_associations` by `slick_id` in batches, without restricting type or rank. Reconcile each collection’s unique `id` values to its own `numberMatched` and match the public counts for each slick.
2. Preserve all returned pairs, including those with `source_verified=true` but no positive score. Build the positive set from each pair’s own `source_score > 0`. Use distinct types across all ranks. Several MMSIs still represent one visible type.
3. When there is no specific human override, label one positive visible type with its name, several `Uncertain`, and none `Unknown`. Only independent evidence that analysis is pending justifies `Pending` or `Infrastructure (Pending)` for infrastructure-only support awaiting vessel analysis.
4. Report unique detections, split human and candidate bases, and keep one visible type separate from several visible types. For example, report “eight detections with positive public vessel matches, three of which also had infrastructure matches.” Do not sum overlapping type groups.

**DARK matches are anonymous.** Use `source_type=DARK` on associations to find radar detections without a confident AIS match. For each slick, compare all positive-scoring types to separate DARK-only from mixed support. Count unique slicks. DARK IDs encode estimated length. A repeated ID cannot link a vessel across detections or establish concealment.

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
    types = sorted({p["source_type"] for p in pairs
                    if p["source_score"] is not None and p["source_score"] > 0})
    review = slick["classification"]
    if review in human:
        origin, basis = human[review], "human_review"
    elif len(types) == 1:
        origin, basis = labels[types[0]], "one_positive_public_type"
    elif types:
        origin, basis = "Uncertain", "multiple_positive_public_types"
    else:
        origin, basis = "Unknown", "no_positive_public_type"
    estimates.append({
        "slick_id": slick["id"], "classification": review,
        "possible_origin": origin, "basis": basis, "positive_public_types": types,
        "public_match_ids": [p["id"] for p in pairs],
    })
Path("origin-estimates.json").write_text(json.dumps(estimates, indent=2) + "\n")
print(f"{len(estimates)} detections, {len(matches)} public matches")
PY
```

Record the time, scope, positive types, pair IDs, verification state and scores alongside derived results. Recompute after review or rescoring. Follow the [refresh guidance](api.md#refreshes) to avoid retaining associations that have disappeared.
