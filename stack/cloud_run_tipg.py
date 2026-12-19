"""infra for cloud run function for orchestration
Reference doc: https://www.pulumi.com/blog/build-publish-containers-iac/
"""

import json

import cloud_run_images
import pulumi
import pulumi_gcp as gcp
from cloud_run_infer import noauth_iam_policy_data
from database import instance, route_env, sql_instance_url
from tipg_staff_access import STAFF_TABLES, staff_invoker_members
from utils import construct_name

config = pulumi.Config()
stack = pulumi.get_stack()

# Only the public projections belong here. Keep v1 and staff collections separate.
slick_config = {"pk": "id", "geomcol": "geometry", "datetimecol": "slick_timestamp"}
api_tables = {
    "curated_slicks": slick_config,
    "raw_detections": slick_config,
    "scene_inventory": {"pk": "id", "geomcol": "geometry", "datetimecol": "start_time"},
    "source_associations": slick_config,
    "source_catalog": {"pk": "id", "geomcol": "geometry"},
    "classification_catalog": {"pk": "id"},
    "source_type_catalog": {"pk": "id"},
    "area_type_catalog": {"pk": "id"},
    "area_catalog": {"pk": "id"},
    "area_associations": {"pk": "id", "datetimecol": "slick_timestamp"},
}

# Service account for Cloud SQL access
cloud_function_service_account = gcp.serviceaccount.Account(
    construct_name("cr-tipg"),
    account_id=f"{stack}-cr-tipg",
    display_name="Service Account for cloud run.",
)

cloud_function_service_account_iam = gcp.projects.IAMMember(
    construct_name("cr-tipg-cloudSqlClient"),
    project=pulumi.Config("gcp").require("project"),
    role="roles/cloudsql.client",
    member=cloud_function_service_account.email.apply(
        lambda email: f"serviceAccount:{email}"
    ),
)

service_name = construct_name("cr-tipg")
default = gcp.cloudrun.Service(
    service_name,
    name=service_name,
    location=pulumi.Config("gcp").require("region"),
    autogenerate_revision_name=True,
    template=gcp.cloudrun.ServiceTemplateArgs(
        spec=gcp.cloudrun.ServiceTemplateSpecArgs(
            service_account_name=cloud_function_service_account.email,
            containers=[
                gcp.cloudrun.ServiceTemplateSpecContainerArgs(
                    # Pin the revision to content: updating :latest alone creates no diff.
                    image=cloud_run_images.cloud_run_tipg_image.repo_digest,
                    envs=[
                        *[
                            gcp.cloudrun.ServiceTemplateSpecContainerEnvArgs(
                                name=name, value=value
                            )
                            for name, value in route_env.items()
                        ],
                        gcp.cloudrun.ServiceTemplateSpecContainerEnvArgs(
                            name="UVICORN_PORT",
                            value="8080",
                        ),
                        gcp.cloudrun.ServiceTemplateSpecContainerEnvArgs(
                            name="DATABASE_URL",
                            value=sql_instance_url,
                        ),
                        gcp.cloudrun.ServiceTemplateSpecContainerEnvArgs(
                            name="TIPG_NAME", value="Cerulean OGC API"
                        ),
                        gcp.cloudrun.ServiceTemplateSpecContainerEnvArgs(
                            name="TIPG_DB_SPATIAL_EXTENT", value="False"
                        ),
                        gcp.cloudrun.ServiceTemplateSpecContainerEnvArgs(
                            name="TIPG_DB_DATETIME_EXTENT", value="False"
                        ),
                        gcp.cloudrun.ServiceTemplateSpecContainerEnvArgs(
                            name="TIPG_DB_ONLY_SPATIAL_TABLES", value="False"
                        ),
                        # EditTheDatabase: explicitly opt collections into the public API.
                        gcp.cloudrun.ServiceTemplateSpecContainerEnvArgs(
                            name="TIPG_DB_SCHEMAS", value=json.dumps(["public", "api"])
                        ),
                        gcp.cloudrun.ServiceTemplateSpecContainerEnvArgs(
                            name="TIPG_TABLE_CONFIG",
                            value=json.dumps(
                                {f"api_{k}": v for k, v in api_tables.items()}
                            ),
                        ),
                        gcp.cloudrun.ServiceTemplateSpecContainerEnvArgs(
                            name="TIPG_DB_TABLES",
                            value=json.dumps(
                                [
                                    *(f"api.{name}" for name in api_tables),
                                    "public.aoi",
                                    "public.aoi_eez",
                                    "public.aoi_iho",
                                    "public.aoi_mpa",
                                    "public.aoi_type",
                                    "public.cls",
                                    "public.layer",
                                    "public.model",
                                    "public.sentinel1_grd",
                                    "public.slick_plus",
                                    "public.source_plus",
                                    "public.source_type",
                                ]
                            ),
                        ),
                        gcp.cloudrun.ServiceTemplateSpecContainerEnvArgs(
                            name="TIPG_DB_FUNCTIONS",
                            value=json.dumps(
                                [
                                    "public.get_slick_subclses",
                                    "public.get_slicks_by_aoi",
                                    "public.get_slicks_by_aoi_or_source",
                                    "public.get_slicks_by_source",
                                    "public.slick_history",
                                ]
                            ),
                        ),
                        gcp.cloudrun.ServiceTemplateSpecContainerEnvArgs(
                            name="TIPG_SORT_COLUMNS", value="False"
                        ),
                        *[
                            gcp.cloudrun.ServiceTemplateSpecContainerEnvArgs(
                                name=f"TIPG_TABLE_CONFIG__public_{geom_table}__GEOMCOL",
                                value="geometry",
                            )
                            for geom_table in [
                                "sentinel1_grd",
                                "orchestrator_run",
                                "slick",
                                "aoi",
                                "slick_plus",
                                "source_infra",
                                "slick_to_source",
                                "get_slicks_by_aoi_or_source",
                                "get_slicks_by_aoi",
                                "get_slicks_by_source",
                            ]
                        ],
                        *[
                            gcp.cloudrun.ServiceTemplateSpecContainerEnvArgs(
                                name=f"TIPG_TABLE_CONFIG__public_{datetime_table}__DATETIMECOL",
                                value="update_time",
                            )
                            for datetime_table in [
                                "layer",
                                "model",
                                "subscription",
                                "aoi_type",
                                "hitl_slick",
                            ]
                        ],
                        gcp.cloudrun.ServiceTemplateSpecContainerEnvArgs(
                            name="TIPG_TABLE_CONFIG__public_sentinel1_grd__DATETIMECOL",
                            value="start_time",
                        ),
                        gcp.cloudrun.ServiceTemplateSpecContainerEnvArgs(
                            name="TIPG_TABLE_CONFIG__public_orchestrator_run__DATETIMECOL",
                            value="inference_start_time",
                        ),
                        gcp.cloudrun.ServiceTemplateSpecContainerEnvArgs(
                            name="TIPG_TABLE_CONFIG__public_slick__DATETIMECOL",
                            value="slick_timestamp",
                        ),
                        gcp.cloudrun.ServiceTemplateSpecContainerEnvArgs(
                            name="TIPG_TABLE_CONFIG__public_slick_plus__DATETIMECOL",
                            value="slick_timestamp",
                        ),
                        gcp.cloudrun.ServiceTemplateSpecContainerEnvArgs(
                            name="TIPG_MAX_FEATURES_PER_QUERY",
                            value=50000,
                        ),
                    ],
                    resources=dict(limits=dict(memory="8Gi", cpu="6000m")),
                    startup_probe=gcp.cloudrun.ServiceTemplateSpecContainerStartupProbeArgs(
                        timeout_seconds=240,
                        period_seconds=240,
                        failure_threshold=3,
                        tcp_socket=gcp.cloudrun.ServiceTemplateSpecContainerStartupProbeTcpSocketArgs(
                            port=8080,
                        ),
                    ),
                ),
            ],
            timeout_seconds=420,
        ),
        metadata=dict(
            annotations={
                "run.googleapis.com/cloudsql-instances": instance.connection_name,
            },
        ),
    ),
    metadata=gcp.cloudrun.ServiceMetadataArgs(
        annotations={
            "run.googleapis.com/launch-stage": "BETA",
        },
    ),
    traffics=[
        gcp.cloudrun.ServiceTrafficArgs(
            percent=100,
            latest_revision=True,
        )
    ],
)
noauth_iam_policy = gcp.cloudrun.IamPolicy(
    construct_name("cr-noauth-iam-policy-tipg"),
    location=default.location,
    project=default.project,
    service=default.name,
    policy_data=noauth_iam_policy_data.policy_data,
)

staff_config = pulumi.Config("tipg-staff")
staff_service = None
if staff_config.get_bool("enabled"):
    staff_name = construct_name("cr-tipg-staff")
    staff_envs = {
        **route_env,
        "UVICORN_PORT": "8080",
        "DATABASE_URL": sql_instance_url,
        "DB_MAX_CONN_SIZE": "4",
        "TIPG_NAME": "Cerulean Staff API",
        "TIPG_CACHECONTROL": "private, no-store",
        "TIPG_DB_SPATIAL_EXTENT": "False",
        "TIPG_DB_DATETIME_EXTENT": "False",
        "TIPG_DB_ONLY_SPATIAL_TABLES": "False",
        "TIPG_DB_TABLES": json.dumps([f"public.{table}" for table in STAFF_TABLES]),
        "TIPG_DB_FUNCTIONS": "[]",
        "TIPG_TABLE_CONFIG__public_slick__GEOMCOL": "geometry",
        "TIPG_TABLE_CONFIG__public_slick__DATETIMECOL": "slick_timestamp",
        "TIPG_TABLE_CONFIG__public_hitl_slick__DATETIMECOL": "update_time",
        "TIPG_TABLE_CONFIG__public_orchestrator_run__DATETIMECOL": "inference_start_time",
        "TIPG_TABLE_CONFIG__public_historical_run__DATETIMECOL": "submission_start_time",
        "TIPG_TABLE_CONFIG__public_slick_to_source__DATETIMECOL": "create_time",
    }
    staff_service = gcp.cloudrun.Service(
        staff_name,
        name=staff_name,
        location=pulumi.Config("gcp").require("region"),
        autogenerate_revision_name=True,
        template=gcp.cloudrun.ServiceTemplateArgs(
            spec=gcp.cloudrun.ServiceTemplateSpecArgs(
                service_account_name=cloud_function_service_account.email,
                containers=[
                    gcp.cloudrun.ServiceTemplateSpecContainerArgs(
                        image=cloud_run_images.cloud_run_tipg_image.repo_digest,
                        envs=[
                            gcp.cloudrun.ServiceTemplateSpecContainerEnvArgs(
                                name=name, value=value
                            )
                            for name, value in staff_envs.items()
                        ],
                        resources=dict(limits=dict(memory="8Gi", cpu="6000m")),
                        startup_probe=gcp.cloudrun.ServiceTemplateSpecContainerStartupProbeArgs(
                            timeout_seconds=240,
                            period_seconds=240,
                            failure_threshold=3,
                            tcp_socket=gcp.cloudrun.ServiceTemplateSpecContainerStartupProbeTcpSocketArgs(
                                port=8080,
                            ),
                        ),
                    ),
                ],
                timeout_seconds=420,
            ),
            metadata=dict(
                annotations={
                    "run.googleapis.com/cloudsql-instances": instance.connection_name,
                    "autoscaling.knative.dev/maxScale": "3",
                },
            ),
        ),
        metadata=gcp.cloudrun.ServiceMetadataArgs(
            annotations={"run.googleapis.com/launch-stage": "BETA"},
        ),
        traffics=[gcp.cloudrun.ServiceTrafficArgs(percent=100, latest_revision=True)],
    )
    gcp.cloudrun.IamPolicy(
        construct_name("cr-tipg-staff-invoker"),
        location=staff_service.location,
        project=staff_service.project,
        service=staff_service.name,
        # Readers send a Google identity token; the deploy account runs the smoke check.
        policy_data=json.dumps(
            {
                "bindings": [
                    {
                        "role": "roles/run.invoker",
                        "members": staff_invoker_members(
                            staff_config.get_object("readers") or []
                        ),
                    }
                ]
            }
        ),
    )
