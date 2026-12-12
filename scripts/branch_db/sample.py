"""Explicit export projections. New tables and columns receive no PROD data by default."""

# Only public reference fields. No users, accounts, subscriptions, filters, sessions,
# verifications, user AOIs, private tags, historical CLI commands or free-form logs.
REFERENCE = {
    "alembic_version": "version_num",
    "aoi_type": "id table_name long_name short_name",
    "cls": "id short_name long_name supercls description",
    "frequency": "id short_name long_name",
    "permission": "id short_name long_name",
    "source_type": "id table_name long_name short_name ext_id_name",
    "supported_locale": "code english_name native_name text_direction fallback_code is_default is_active sort_order",
    "layer": "id short_name long_name start_time end_time update_time",
    "model": "id type layers cls_map name tile_width_m tile_width_px epochs thresholds backbone_size pixel_f1 instance_f1 update_time",
}
TRANSLATIONS = {
    "cls": "long_name description",
    "tag": "long_name description citation",
    "aoi_type": "long_name citation",
    "source_type": "long_name citation",
    "frequency": "long_name",
    "permission": "long_name",
    "layer": "long_name notes citation",
    "aoi": "name",
}

# Capture recent and historical runs, plus cases that uniform sampling often misses.
# Fetch IDs once under the same MVCC snapshot as pg_dump and all the COPY statements.
RUN_LIMIT = 1000
RUNS = """
WITH priority AS (
    (SELECT id FROM orchestrator_run WHERE sentinel1_grd IS NOT NULL
     ORDER BY id DESC LIMIT 100)
    UNION
    (SELECT id FROM orchestrator_run WHERE sentinel1_grd IS NOT NULL
     ORDER BY id LIMIT 100)
    UNION
    (SELECT orchestrator_run FROM slick ORDER BY id DESC LIMIT 100)
    UNION
    (SELECT s.orchestrator_run FROM hitl_slick h JOIN slick s ON s.id=h.slick
     ORDER BY h.id DESC LIMIT 50)
    UNION
    (SELECT s.orchestrator_run FROM hitl_request h JOIN slick s ON s.id=h.slick
     ORDER BY h.id DESC LIMIT 25)
    UNION
    (SELECT s.orchestrator_run FROM slick_to_source a JOIN slick s ON s.id=a.slick
     ORDER BY a.id DESC LIMIT 100)
    UNION
    (SELECT orchestrator_run FROM slick WHERE NOT active OR geometry_count > 1
     ORDER BY id DESC LIMIT 50)
), recent AS (
    SELECT id FROM orchestrator_run ORDER BY id DESC LIMIT %(limit)s
)
SELECT id FROM (
    SELECT id, 0 AS tier FROM priority
    UNION ALL
    SELECT id, 1 FROM recent WHERE id NOT IN (SELECT id FROM priority)
) candidates ORDER BY tier, id DESC LIMIT %(limit)s
"""
PUBLIC_AOIS = """SELECT a.id FROM aoi a JOIN aoi_type t ON t.id=a.type
    WHERE t.short_name IN ('EEZ','IHO','MPA')
    AND NOT EXISTS (SELECT FROM aoi_user u WHERE u.aoi_id=a.id)"""
PUBLIC_TAGS = "SELECT id FROM tag WHERE public IS TRUE"


def projections(cur, *, full_history=False):
    """Yield (table, column names, SELECT) using only trusted, static identifiers."""
    params = {}
    aois = PUBLIC_AOIS
    slicks = "SELECT id FROM slick WHERE orchestrator_run = ANY(%(runs)s)"
    if not full_history:
        cur.execute(RUNS, {"limit": RUN_LIMIT})
        params["runs"] = [row[0] for row in cur]
        if not params["runs"]:
            raise ValueError("No eligible runs")
        # Resolve IDs once for chunks, translations and subtype tables. Empty
        # AOIs are valid. Never include a user-defined area, even if linked.
        cur.execute(
            f"""{PUBLIC_AOIS} AND a.id IN (
                SELECT aoi FROM slick_to_aoi WHERE slick IN ({slicks}))""",
            params,
        )
        params["aois"] = [row[0] for row in cur]
        aois = "SELECT unnest(%(aois)s::bigint[])"

    def sampled(clause):
        return "" if full_history else clause

    def sample(table, columns, clause="", **substitutions):
        names = columns.split() + list(substitutions)
        expressions = [substitutions.get(name, f't."{name}"') for name in names]
        query = f'SELECT {",".join(expressions)} FROM "{table}" t {clause}'
        return table, names, cur.mogrify(query, params).decode()

    for table, columns in REFERENCE.items():
        extra = (
            {
                "file_path": "CASE WHEN t.file_path ~ '^[a-zA-Z0-9_./-]+$' THEN t.file_path ELSE 'sample-' || t.id END"
            }
            if table == "model"
            else {}
        )
        yield sample(table, columns, **extra)
    yield sample(
        "tag",
        "id short_name long_name public source_profile read_perm write_perm",
        "WHERE t.public IS TRUE",
    )
    for base, fields in TRANSLATIONS.items():
        where = "WHERE t.status = 'published'"
        if base == "tag":
            where += f" AND t.tag_id IN ({PUBLIC_TAGS})"
        if base == "aoi":
            where += f" AND t.aoi_id IN ({aois})"
        yield sample(
            f"{base}_i18n",
            f"{base}_id locale {fields} status quality source_checksum",
            where,
        )
    for table, key, columns in (
        ("aoi", "id", "id type name geometry"),
        ("aoi_chunks", "id", "id geometry"),
        ("aoi_eez", "aoi_id", "aoi_id mrgid sovereigns"),
        ("aoi_iho", "aoi_id", "aoi_id mrgid"),
        ("aoi_mpa", "aoi_id", "aoi_id wdpaid desig desig_type status_yr parent_iso"),
    ):
        yield sample(table, columns, f"WHERE t.{key} IN ({aois})")

    selected = "FROM orchestrator_run WHERE id = ANY(%(runs)s)"
    yield sample(
        "trigger",
        "id trigger_time scene_count filtered_scene_count",
        sampled(f"WHERE t.id IN (SELECT trigger {selected})"),
        trigger_logs="'redacted'",
        trigger_type="'snapshot'",
    )
    yield sample(
        "sentinel1_grd",
        "id scene_id absolute_orbit_number mode polarization scihub_ingestion_time start_time end_time geometry",
        sampled(f"WHERE t.id IN (SELECT sentinel1_grd {selected})"),
        url="'https://example.invalid/scene/' || t.id",
    )
    yield sample(
        "orchestrator_run",
        "id inference_start_time inference_end_time base_tiles offset_tiles zoom scale success geometry "
        "trigger model sentinel1_grd asa_vessel_time asa_infra_time asa_dark_time asa_natural_time sea_ice_date",
        sampled("WHERE t.id = ANY(%(runs)s)"),
        inference_run_logs="'redacted'",
    )
    yield sample(
        "slick",
        "id slick_timestamp geometry active orchestrator_run create_time inference_idx cls hitl_cls "
        "machine_confidence aspect_ratio_factor length area perimeter centroid polsby_popper "
        "fill_factor geometry_count largest_area median_area geometric_slick_potential",
        sampled("WHERE t.orchestrator_run = ANY(%(runs)s)"),
        precursor_slicks="t.precursor_slicks"
        if full_history
        else f"""CASE WHEN t.precursor_slicks IS NOT NULL THEN
            ARRAY(SELECT p FROM unnest(t.precursor_slicks) p WHERE p IN ({slicks})) END""",
    )
    yield sample(
        "slick_to_aoi",
        "slick aoi",
        f"WHERE t.aoi IN ({aois})" + sampled(f" AND t.slick IN ({slicks})"),
    )

    # Replace source identifiers, tracks and exact source locations. Preserve the
    # source graph and use the associated slick's centroid for spatial joins.
    sources = """SELECT sid, point, row_number() OVER (ORDER BY sid) AS fake_source
        FROM (SELECT DISTINCT ON (a.source) a.source AS sid,
        ST_Centroid(s.geometry::geometry)::geography AS point
        FROM slick_to_source a JOIN slick s ON s.id=a.slick
        WHERE s.orchestrator_run = ANY(%(runs)s) ORDER BY a.source, s.id) selected_sources"""
    if full_history:
        # Include even unassociated sources. Avoid repeatedly grouping the
        # entire association history to invent replacement coordinates.
        sources = """SELECT sid, fake_source, ST_SetSRID(ST_Point(
            (fake_source * 7919 %% 36000) / 100.0 - 180,
            (fake_source * 3571 %% 16000) / 100.0 - 80),4326)::geography AS point
            FROM (SELECT id AS sid, row_number() OVER (ORDER BY id) AS fake_source
                  FROM source) numbered"""
    yield sample(
        "source",
        "type",
        f"JOIN ({sources}) x ON x.sid=t.id",
        id="x.fake_source",
        ext_id="'sample-' || x.fake_source",
    )
    for table in ("source_vessel", "source_infra", "source_dark", "source_natural"):
        extra = {} if table == "source_vessel" else {"geometry": "x.point"}
        yield sample(
            table,
            "",
            f"JOIN ({sources}) x ON x.sid=t.source_id",
            source_id="x.fake_source",
            **extra,
        )
    yield sample(
        "source_to_tag",
        "source_type tag create_time",
        f"""JOIN source s ON s.ext_id=t.source_ext_id AND s.type=t.source_type
            JOIN ({sources}) x ON x.sid=s.id WHERE t.tag IN ({PUBLIC_TAGS})""",
        source_ext_id="'sample-' || x.fake_source",
    )

    # A stable mapping within this sample, with no reads from the users table.
    review_filter = sampled(f" AND slick IN ({slicks})")
    reviewers = f"""SELECT uid, row_number() OVER (ORDER BY uid) AS fake FROM (
        SELECT "user" AS uid FROM hitl_request WHERE true {review_filter}
        UNION SELECT "user" FROM hitl_slick WHERE true {review_filter}
        UNION SELECT hitl_user FROM slick_to_source
            WHERE hitl_user IS NOT NULL {review_filter}
        ) u"""
    yield (
        "users",
        ["id", "email"],
        cur.mogrify(
            f"SELECT fake, 'reviewer-' || fake || '@example.invalid' FROM ({reviewers}) r",
            params,
        ).decode(),
    )
    for table, fields in (
        ("hitl_slick", "id slick cls confidence update_time is_duplicate"),
        ("hitl_request", "id slick date_requested date_notified"),
    ):
        yield sample(
            table,
            fields,
            f'JOIN ({reviewers}) r ON t."user"=r.uid'
            + sampled(f" WHERE t.slick IN ({slicks})"),
            user="r.fake",
        )
    yield sample(
        "slick_to_source",
        "id slick active coincidence_score collated_score rank create_time "
        "hitl_verification hitl_confidence hitl_time",
        f"JOIN ({sources}) x ON x.sid=t.source LEFT JOIN ({reviewers}) r ON r.uid=t.hitl_user "
        + (
            "JOIN slick s ON s.id=t.slick"
            if full_history
            else f"WHERE t.slick IN ({slicks})"
        ),
        source="x.fake_source",
        hitl_user="r.fake",
        geometry="ST_Centroid(s.geometry::geometry)::geography"
        if full_history
        else "x.point",
        geojson_fc="""'{"type":"FeatureCollection","features":[]}'::json""",
    )
