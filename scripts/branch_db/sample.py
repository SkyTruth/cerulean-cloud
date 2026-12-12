"""Only these SELECTs can export rows. Column aliases are the destination columns."""

from psycopg import sql

RUN_LIMIT = 1000
STAFF = "email ~* '^[^@[:space:]]+@skytruth[.]org$'"
ROLE = f"""CASE WHEN {STAFF} AND "emailVerified" AND banned IS NOT TRUE
           THEN 'admin' ELSE 'user' END"""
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


def projections(src, full):
    # Only STAGING streams the entire observation history, including unlinked rows.
    if full:
        run_filter = slick_filter = triggers = scenes = linked = ""
        precursors = "precursor_slicks"
        sources = """SELECT sid,fake,ST_SetSRID(ST_Point((fake*7919 % 36000)/100.0-180,
            (fake*3571 % 16000)/100.0-80),4326)::geography AS point
            FROM (SELECT id AS sid,row_number() OVER (ORDER BY id) AS fake FROM source) numbered"""
    else:
        ids = [row[0] for row in src.execute(RUNS)]
        runs = sql.Literal(ids).as_string(src) + "::bigint[]"
        run_filter = f"WHERE id = ANY({runs})"
        slick_filter = f"WHERE orchestrator_run = ANY({runs})"
        triggers = f"WHERE id IN (SELECT trigger FROM orchestrator_run {run_filter})"
        scenes = (
            f"WHERE id IN (SELECT sentinel1_grd FROM orchestrator_run {run_filter})"
        )
        slicks = f"SELECT id FROM slick {slick_filter}"
        linked = f" AND slick IN ({slicks})"
        precursors = f"""CASE WHEN precursor_slicks IS NOT NULL THEN
            ARRAY(SELECT p FROM unnest(precursor_slicks) p WHERE p IN ({slicks})) END"""
        sources = f"""SELECT sid,point,row_number() OVER (ORDER BY sid) AS fake FROM (
            SELECT DISTINCT ON (a.source) a.source AS sid,ST_Centroid(s.geometry::geometry)::geography AS point
            FROM slick_to_source a JOIN slick s ON s.id=a.slick
            WHERE s.orchestrator_run = ANY({runs}) ORDER BY a.source,s.id) matched"""
    tags = "SELECT id FROM tag WHERE public IS TRUE"

    reference = {
        "alembic_version": "version_num",
        "aoi_type": "id,table_name,long_name,short_name",
        "cls": "id,short_name,long_name,supercls,description",
        "frequency": "id,short_name,long_name",
        "permission": "id,short_name,long_name",
        "source_type": "id,table_name,long_name,short_name,ext_id_name",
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
    for base, fields in {
        "cls": "long_name,description",
        "tag": "long_name,description,citation",
        "layer": "long_name,notes,citation",
        "aoi_type": "long_name,citation",
        "source_type": "long_name,citation",
        "frequency": "long_name",
        "permission": "long_name",
    }.items():
        public = f" AND tag_id IN ({tags})" if base == "tag" else ""
        queries[base + "_i18n"] = f"""
            SELECT {base}_id,locale,{fields},status,quality,source_checksum
            FROM {base}_i18n WHERE status='published'{public}"""
    queries["trigger"] = f"""SELECT id,trigger_time,scene_count,filtered_scene_count,
        'redacted' AS trigger_logs,'snapshot' AS trigger_type FROM trigger {triggers}"""
    queries["sentinel1_grd"] = f"""
        SELECT id,scene_id,absolute_orbit_number,mode,polarization,
        scihub_ingestion_time,start_time,end_time,geometry,'https://example.invalid/scene/' || id AS url
        FROM sentinel1_grd {scenes}"""
    queries["orchestrator_run"] = f"""
        SELECT id,inference_start_time,inference_end_time,base_tiles,offset_tiles,
        git_hash,git_tag,zoom,scale,success,geometry,trigger,model,sentinel1_grd,asa_vessel_time,asa_infra_time,
        asa_dark_time,asa_natural_time,sea_ice_date,'redacted' AS inference_run_logs
        FROM orchestrator_run {run_filter}"""
    queries["slick"] = f"""
        SELECT id,slick_timestamp,create_time,geometry,centerlines,active,orchestrator_run,inference_idx,cls,hitl_cls,
        machine_confidence,aspect_ratio_factor,length,area,perimeter,centroid,polsby_popper,fill_factor,
        geometry_count,largest_area,median_area,geometric_slick_potential,
        {precursors} AS precursor_slicks FROM slick {slick_filter}"""

    # Keep staff even without reviews. Allocate placeholder IDs above every staff ID.
    reviewers = f"""(WITH staff AS (
        SELECT id,email,"emailVerified",banned FROM users WHERE {STAFF})
        SELECT uid,email,"emailVerified",banned,
            coalesce(id, (SELECT coalesce(max(id),0) FROM staff) + row_number() OVER (ORDER BY uid)) AS reviewer
        FROM (
        SELECT "user" AS uid FROM hitl_request WHERE true {linked}
        UNION SELECT "user" FROM hitl_slick WHERE true {linked}
        UNION SELECT hitl_user FROM slick_to_source WHERE hitl_user IS NOT NULL {linked}
        ) u FULL JOIN staff ON staff.id=uid) r"""
    queries["users"] = f"""SELECT reviewer AS id,
        coalesce(email,'reviewer-' || reviewer || '@example.invalid') AS email,
        "emailVerified",banned,{ROLE} AS role FROM {reviewers}"""
    for table, fields in (
        ("hitl_slick", "cls,confidence,update_time,is_duplicate"),
        ("hitl_request", "date_requested,date_notified"),
    ):
        queries[table] = f"""SELECT id,slick,{fields},reviewer AS "user" FROM {table} h
            JOIN {reviewers} ON h."user"=uid WHERE true {linked}"""

    queries["source"] = (
        f"SELECT type,fake AS id,'sample-' || fake AS ext_id FROM source JOIN ({sources}) x ON sid=id"
    )
    for kind in ("vessel", "infra", "dark", "natural"):
        geometry = "" if kind == "vessel" else ",point AS geometry"
        queries[f"source_{kind}"] = (
            f"SELECT fake AS source_id{geometry} FROM source_{kind} JOIN ({sources}) x ON sid=source_id"
        )
    queries["source_to_tag"] = f"""
        SELECT source_type,tag,create_time,'sample-' || fake AS source_ext_id
        FROM source_to_tag t JOIN source s ON s.type=t.source_type AND s.ext_id=t.source_ext_id
        JOIN ({sources}) x ON sid=s.id WHERE tag IN ({tags})"""
    point = "ST_Centroid(s.geometry::geometry)::geography" if full else "x.point"
    queries["slick_to_source"] = f"""
        SELECT a.id,slick,a.active,coincidence_score,collated_score,rank,a.create_time,
        hitl_verification,hitl_confidence,hitl_time,fake AS source,reviewer AS hitl_user,{point} AS geometry,
        '{{"type":"FeatureCollection","features":[]}}'::json AS geojson_fc
        FROM slick_to_source a JOIN ({sources}) x ON sid=a.source LEFT JOIN {reviewers} ON uid=a.hitl_user
        {"JOIN slick s ON s.id=a.slick" if full else "WHERE true" + linked}"""
    return queries.items()
