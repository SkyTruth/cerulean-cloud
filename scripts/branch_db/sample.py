"""Only these SELECTs can export rows. Column aliases are the destination columns."""

import re

from psycopg import sql

RUN_LIMIT = 1000
STAFF = "email ~* '^[^@[:space:]]+@skytruth[.]org$'"
ROLE = """CASE WHEN "emailVerified" AND banned IS NOT TRUE
           THEN 'admin' ELSE 'user' END"""
PUBLIC_AOI_TYPES = "SELECT id FROM aoi_type WHERE short_name IN ('EEZ','IHO','MPA')"
# Reserve room for older and uncommon cases, fill the rest with recent runs.
RUNS = f"""
WITH priority AS (
    (SELECT id FROM orchestrator_run WHERE sentinel1_grd IS NOT NULL ORDER BY id LIMIT 100)
    UNION (SELECT id FROM orchestrator_run WHERE sentinel1_grd IS NOT NULL ORDER BY id DESC LIMIT 100)
    UNION (SELECT orchestrator_run FROM slick ORDER BY id DESC LIMIT 100)
    UNION (SELECT orchestrator_run FROM hitl_slick h JOIN slick s ON s.id=h.slick ORDER BY h.id DESC LIMIT 50)
    UNION (SELECT orchestrator_run FROM hitl_request h JOIN slick s ON s.id=h.slick ORDER BY h.id DESC LIMIT 25)
    UNION (SELECT orchestrator_run FROM slick_to_source a JOIN slick s ON s.id=a.slick ORDER BY a.id DESC LIMIT 100)
    UNION (SELECT orchestrator_run FROM slick WHERE NOT active OR geometry_count>1 ORDER BY id DESC LIMIT 50)
), recent AS (SELECT id FROM orchestrator_run ORDER BY id DESC LIMIT {RUN_LIMIT})
SELECT id FROM (
    SELECT id, 0 AS tier FROM priority
    UNION ALL SELECT id, 1 FROM recent WHERE id NOT IN (SELECT id FROM priority)
) candidates ORDER BY tier, id DESC LIMIT {RUN_LIMIT}
"""


def scene_url_sql(endpoint):
    """Use the destination stack's public tile template, never a source URL or key."""
    endpoint = endpoint.rstrip("/")
    if not re.fullmatch(
        r"https://[a-z0-9]+\.execute-api\.eu-central-1\.amazonaws\.com", endpoint
    ):
        raise ValueError("Unexpected TiTiler endpoint")
    prefix = endpoint + "/tiles/WebMercatorQuad/{z}/{x}/{y}?scene_id="
    return sql.SQL("{} || scene_id || '&bands=vv&scale=1&rescale=0,255'").format(
        sql.Literal(prefix)
    )


def projections(src, staging_endpoint):
    def ids(query):
        values = [row[0] for row in src.execute(query)]
        return sql.Literal(values).as_string(src) + "::bigint[]"

    public_areas = f"""SELECT id FROM aoi WHERE type IN ({PUBLIC_AOI_TYPES})
        AND NOT EXISTS (SELECT FROM aoi_user WHERE aoi_id=aoi.id)"""
    # Only STAGING streams the entire observation history, including unlinked rows.
    full = staging_endpoint is not None
    if full:
        # Construct the full history in one pass, before indexing the candidate.
        scene_url = scene_url_sql(staging_endpoint).as_string(src)
        trigger_fields = "trigger_logs,trigger_type"
        selected = "FROM orchestrator_run"
        slick_filter = triggers = scenes = linked = ""
        precursors = "precursor_slicks"
        areas = public_areas
    else:
        scene_url = "'https://example.invalid/scene/' || id"
        trigger_fields = "'redacted' AS trigger_logs,'snapshot' AS trigger_type"
        runs = ids(RUNS)
        selected = f"FROM orchestrator_run WHERE id = ANY({runs})"
        triggers = f"WHERE id IN (SELECT trigger {selected})"
        scenes = f"WHERE id IN (SELECT sentinel1_grd {selected})"
        slick_filter = f"WHERE orchestrator_run = ANY({runs})"
        slicks = f"SELECT id FROM slick {slick_filter}"
        linked = f" AND slick IN ({slicks})"
        precursors = f"""CASE WHEN precursor_slicks IS NOT NULL THEN
            ARRAY(SELECT p FROM unnest(precursor_slicks) p WHERE p IN ({slicks})) END"""
        areas = ids(
            f"{public_areas} AND id IN (SELECT aoi FROM slick_to_aoi WHERE true {linked})"
        )

    def source_filter(key):
        return (
            "true"
            if full
            else f"{key} IN (SELECT source FROM slick_to_source WHERE true {linked})"
        )

    tags = "SELECT id FROM tag WHERE public IS TRUE"

    reference = {
        "alembic_version": "version_num",
        "aoi_type": "id,table_name,long_name,short_name,source_url,citation,update_time",
        "cls": "id,short_name,long_name,supercls,description",
        "frequency": "id,short_name,long_name",
        "permission": "id,short_name,long_name",
        "source_type": "id,table_name,long_name,short_name,ext_id_name,citation",
        "supported_locale": "code,english_name,native_name,text_direction,fallback_code,is_default,is_active,sort_order",
        "layer": """id,short_name,long_name,start_time,end_time,update_time,
            CASE WHEN source_url ~ '^https://storage[.]googleapis[.]com/ceruleanml/aux_datasets/[a-zA-Z0-9_./-]+$'
            THEN source_url END AS source_url""",
        "model": """id,type,layers,cls_map,name,tile_width_m,tile_width_px,epochs,thresholds,backbone_size,
            pixel_f1,instance_f1,update_time,CASE WHEN file_path ~ '^[a-zA-Z0-9_./-]+$'
            THEN file_path ELSE 'sample-' || id END AS file_path""",
    }
    queries = {
        table: f"SELECT {cols} FROM {table}" for table, cols in reference.items()
    }
    queries["tag"] = (
        "SELECT id,short_name,long_name,description,citation,public,source_profile,read_perm,write_perm FROM tag WHERE public"
    )
    for table, fields in {
        "aoi": "id,type,name,geometry",
        "aoi_chunks": "id,geometry",
        "aoi_eez": "aoi_id,mrgid,sovereigns",
        "aoi_iho": "aoi_id,mrgid",
        "aoi_mpa": "aoi_id,wdpaid,desig,desig_type,status_yr,mang_auth,parent_iso",
    }.items():
        key = "id" if table in ("aoi", "aoi_chunks") else "aoi_id"
        queries[table] = f"SELECT {fields} FROM {table} WHERE {key} = ANY({areas})"
    queries["slick_to_aoi"] = (
        f"SELECT slick,aoi FROM slick_to_aoi WHERE aoi = ANY({areas}){linked}"
    )
    filters = {"tag": f" AND tag_id IN ({tags})", "aoi": f" AND aoi_id = ANY({areas})"}
    for base, fields in {
        "cls": "long_name,description",
        "tag": "long_name,description,citation",
        "layer": "long_name,notes,citation",
        "aoi": "name",
        "aoi_type": "long_name,citation",
        "source_type": "long_name,citation",
        "frequency": "long_name",
        "permission": "long_name",
    }.items():
        queries[base + "_i18n"] = f"""
            SELECT {base}_id,locale,{fields},status,quality,source_checksum
            FROM {base}_i18n WHERE status='published'{filters.get(base, "")}"""
    queries["trigger"] = f"""SELECT id,trigger_time,scene_count,filtered_scene_count,
        {trigger_fields} FROM trigger {triggers}"""
    queries["sentinel1_grd"] = f"""
        SELECT id,scene_id,absolute_orbit_number,mode,polarization,
        scihub_ingestion_time,start_time,end_time,geometry,{scene_url} AS url
        FROM sentinel1_grd {scenes}"""
    queries["orchestrator_run"] = f"""
        SELECT id,inference_start_time,inference_end_time,base_tiles,offset_tiles,
        git_hash,git_tag,zoom,scale,success,geometry,trigger,model,sentinel1_grd,asa_vessel_time,asa_infra_time,
        asa_dark_time,asa_natural_time,asa_batch_queued_at,sea_ice_date,'redacted' AS inference_run_logs
        {selected}"""
    queries["slick"] = f"""
        SELECT id,slick_timestamp,create_time,geometry,centerlines,active,orchestrator_run,inference_idx,cls,hitl_cls,
        machine_confidence,aspect_ratio_factor,length,area,perimeter,centroid,polsby_popper,fill_factor,
        geometry_count,largest_area,median_area,geometric_slick_potential,
        {precursors} AS precursor_slicks FROM slick {slick_filter}"""

    # cerulean-ui checks all five profile fields before letting staff past onboarding.
    staff = f"SELECT id FROM users WHERE {STAFF}"
    queries["users"] = f"""SELECT id,email,"emailVerified",banned,{ROLE} AS role,
        NULL::boolean AS "emailConsent",
        'Test' AS "firstName",'Staff' AS "lastName",'SkyTruth' AS organization,
        '["environmentalOrganization"]'::jsonb AS "organizationType",'USA' AS location
        FROM users WHERE {STAFF}"""
    for table, fields in (
        ("hitl_slick", "cls,confidence,update_time,is_duplicate"),
        ("hitl_request", "date_requested,date_notified"),
    ):
        queries[table] = f"""SELECT id,slick,{fields},"user" FROM {table}
            WHERE "user" IN ({staff}){linked}"""

    queries["source"] = f"SELECT id,type,ext_id FROM source WHERE {source_filter('id')}"
    for kind, fields in {
        "vessel": "ext_name,ext_shiptype,flag",
        "infra": "geometry,ext_name,operator,sovereign,orig_yr,last_known_status,first_detection,last_detection,mmsi",
        "dark": "geometry,scene_id,length_m,detection_probability",
        "natural": "geometry",
    }.items():
        queries[f"source_{kind}"] = (
            f"SELECT source_id,{fields} FROM source_{kind} WHERE {source_filter('source_id')}"
        )
    # This placeholder exists on fresh installs but is absent on PROD.
    if not src.execute("SELECT to_regclass('public.source_natural')").fetchone()[0]:
        del queries["source_natural"]
    queries["source_to_tag"] = f"""
        SELECT source_type,tag,create_time,source_ext_id
        FROM source_to_tag t JOIN source s ON s.type=t.source_type AND s.ext_id=t.source_ext_id
        WHERE tag IN ({tags}) AND {source_filter("s.id")}"""
    queries["slick_to_source"] = f"""
        SELECT id,slick,source,active,coincidence_score,collated_score,rank,create_time,
        git_hash,git_tag,geometry,geojson_fc,hitl_verification,hitl_confidence,hitl_time,
        CASE WHEN hitl_user IN ({staff}) THEN hitl_user END AS hitl_user
        FROM slick_to_source WHERE true {linked}"""
    return queries.items()
