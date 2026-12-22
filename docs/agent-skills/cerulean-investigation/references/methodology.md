# Interpreting Cerulean data

Public sources: [methods](https://skytruth.org/cerulean/methods), [FAQ](https://skytruth.org/faq#cerulean), [slick details guide](https://skytruth.org/cerulean/guide-slick-details).

## What a detection is

Cerulean runs a model over Sentinel-1 radar images and outlines dark, smooth patches of sea. Oil smooths the surface; so do calm water, wind shadows, natural films, algae and internal waves. A missing detection can mean no image, unsuitable wind, a processing gap, a model miss or a filter.

Source matching is a second model. It compares each detection with nearby infrastructure right away. Once vessel tracks arrive, it compares elongated detections with AIS tracks from 8 hours before to 6 hours after the image and with radar detections without a confident AIS match (`DARK`). [`vessel_analysis`](api.md#vessel-comparison) shows whether that second comparison has finished, or was skipped because the detection is too compact. The collated score ranks candidates. It cannot establish a probability or a discharge. An unmatched radar detection cannot establish whether a vessel was broadcasting AIS.

## Evidence ladder

| Evidence | Supports | Does not support alone |
|---|---|---|
| Radar image and polygon | A dark surface pattern at a place and time | Oil, volume, source, one distinct event |
| Geometric score | Screening ambiguous or unreviewed detections without a scored vessel, infrastructure or dark-vessel match | Oil, source, probability |
| Curated membership | Passing the automatic [screen](api.md#quality-screen) | Selection or checking by a person |
| Collated source score | Ranking candidate sources for review | Responsibility, probability |
| Latest human class | "Human-classified apparent oil", ambiguous, or not oil | Independent confirmation; the reviewer saw the same imagery |
| Reviewer-verified source | "Association judged likely by a reviewer" | Responsibility, intent, legality |
| Independent evidence: other imagery, field sample, incident report | The specific claim it covers | Other claims |

For a [possible origin](origin.md), start with a specific human origin. Otherwise, consider every public type with a positive score or a verified match, even when the verified score is zero, negative or missing. Keep counts of positive support separate. Agreement among candidates cannot establish oil or responsibility.

## Recent data

Vessel tracks usually arrive about three days after the image. Until then a detection has no new vessel or dark-vessel matches. Read `vessel_analysis` on each detection instead of judging by its age, and treat `not_recorded` as provisional, including matches already present. Record image and retrieval times. Recheck as new matching and human reviews arrive. Older detections can also change.

## Coverage context

Coverage is usually supporting context. For a small AOI or a period under one year, make it explicit in the main answer: how much of the requested area intersects inventoried scene footprints, on which dates, and with what gaps. Use the [API recipe](api.md#coverage-context). Even 100% intersected once is not continuous monitoring; sparse footprints or long gaps prevent extrapolating detection counts or absence of detections to the whole area and period.

Distinguish inventoried footprints, confirmed processing and usable imagery. In `api.scene_inventory`, separate successful runs with zero retained detections from null counts, which indicate no successful result for the latest attempt. Several detections in one scene can reflect a single observation. An empty query cannot establish how often the area was observed.

## Before comparing areas, periods, vessels or companies

1. **Population:** detection records, reviewed detections, candidate associations, or grouped events?
2. **Coverage:** compare observation dates, footprint intersections and gaps where independently available. Disclose missing coverage.
3. **Conditions:** wind, sea state, season, processing gaps.
4. **Dependence:** repeated or overlapping detections of one event are not independent.
5. **Selection:** the same filters, dates and review effort. Source matching favors AIS-broadcasting vessels and mapped infrastructure.
6. **Method versions.** Record `processing_git_tag` where available. Matching methods may change between downloads.
7. **Denominator:** comparable usable observations of the same area, where established; raw scene counts or calendar duration alone do not establish exposure.

Without these, report a descriptive sample, not rates, trends or rankings of polluters.

Area is in m² in the API and km² on the map. A sum of polygon areas counts overlapping coverage more than once; it measures neither unique area nor volume.

## Wording

| Avoid | Use |
|---|---|
| Confirmed oil spills | Potential slick detections; "human-classified apparent oil" where reviewed |
| An 80% probability of oil | Score 0.8; no probability calibration is published |
| Vessel X dumped oil illegally | A model associated this detection with vessel X; cause, responsibility and legality are unresolved |
| Five spills | Five detection records from N scenes; how they relate as events is unknown |
| The area is clean | No detections matched this query at retrieval time |
| Worst polluters | Candidate associations prioritized for review |

Useful next evidence: imagery from other sensors, field observations, operator or authority incident reports, expert review. Agents may draft a verification request; sending it, or contacting anyone, needs the user's authorization.

## Terms and attribution

SkyTruth's [terms of service](https://skytruth.org/terms-of-service), effective 2026-05-04, limit use to environmental conservation and license data, maps and images CC BY-SA 4.0: credit SkyTruth, link the license, and disclose your modifications. AIS-derived content may carry Global Fishing Watch terms.

Citation: SkyTruth Cerulean, [year], [map](https://cerulean.skytruth.org/) / [API](https://api.cerulean.skytruth.org/), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); accessed [UTC date]. Filtering and analysis by [your organization]; modifications: [description]. SkyTruth has not reviewed these conclusions.
