"""Public and staff Cerulean TiPG Cloud Run services."""

import json

import cloud_run_images
import pulumi
import pulumi_gcp as gcp
from cloud_run_infer import noauth_iam_policy_data
from database import instance, sql_instance_url
from pulumi_command import local
from tipg_staff_access import READER, STAFF_TABLES
from utils import construct_name

stack = pulumi.get_stack()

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


def tipg_service(service_name, service_account, envs, *, staff=False, depends_on=None):
    return gcp.cloudrun.Service(
        service_name,
        name=service_name,
        opts=pulumi.ResourceOptions(depends_on=depends_on),
        location=pulumi.Config("gcp").require("region"),
        autogenerate_revision_name=True,
        template=gcp.cloudrun.ServiceTemplateArgs(
            spec=gcp.cloudrun.ServiceTemplateSpecArgs(
                service_account_name=service_account.email,
                containers=[
                    gcp.cloudrun.ServiceTemplateSpecContainerArgs(
                        # Pin the revision to content: updating :latest alone creates no diff.
                        image=cloud_run_images.cloud_run_tipg_image.repo_digest,
                        envs=envs,
                        commands=["python"] if staff else None,
                        args=[
                            "-m",
                            "uvicorn",
                            "cerulean_cloud.cloud_run_tipg.staff:create_app",
                            "--factory",
                            "--host",
                            "0.0.0.0",
                            "--proxy-headers",
                        ]
                        if staff
                        else None,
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
                    **({"autoscaling.knative.dev/maxScale": "3"} if staff else {}),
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


service_name = construct_name("cr-tipg")


def envs(settings):
    return [
        gcp.cloudrun.ServiceTemplateSpecContainerEnvArgs(name=name, value=value)
        for name, value in settings.items()
    ]


catalog_settings = {
    "TIPG_DB_SPATIAL_EXTENT": "False",
    "TIPG_DB_DATETIME_EXTENT": "False",
    "TIPG_DB_ONLY_SPATIAL_TABLES": "False",
}
# EditTheDatabase: explicitly opt collections into the anonymous API.
public_tables = [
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
public_functions = [
    "public.get_slick_subclses",
    "public.get_slicks_by_aoi",
    "public.get_slicks_by_aoi_or_source",
    "public.get_slicks_by_source",
    "public.slick_history",
]
public_envs = envs(
    {
        "UVICORN_PORT": "8080",
        "DATABASE_URL": sql_instance_url,
        "TIPG_NAME": "Cerulean OGC API",
        **catalog_settings,
        "TIPG_DB_TABLES": json.dumps(public_tables),
        "TIPG_DB_FUNCTIONS": json.dumps(public_functions),
        "TIPG_SORT_COLUMNS": "False",
        **{
            f"TIPG_TABLE_CONFIG__public_{table}__GEOMCOL": "geometry"
            for table in (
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
            )
        },
        **{
            f"TIPG_TABLE_CONFIG__public_{table}__DATETIMECOL": "update_time"
            for table in (
                "layer",
                "model",
                "subscription",
                "aoi_type",
                "hitl_slick",
            )
        },
        "TIPG_TABLE_CONFIG__public_sentinel1_grd__DATETIMECOL": "start_time",
        "TIPG_TABLE_CONFIG__public_orchestrator_run__DATETIMECOL": "inference_start_time",
        "TIPG_TABLE_CONFIG__public_slick__DATETIMECOL": "slick_timestamp",
        "TIPG_TABLE_CONFIG__public_slick_plus__DATETIMECOL": "slick_timestamp",
        "TIPG_MAX_FEATURES_PER_QUERY": "50000",
    }
)
default = tipg_service(service_name, cloud_function_service_account, public_envs)
noauth_iam_policy = gcp.cloudrun.IamPolicy(
    construct_name("cr-noauth-iam-policy-tipg"),
    location=default.location,
    project=default.project,
    service=default.name,
    policy_data=noauth_iam_policy_data.policy_data,
)

staff_config = pulumi.Config("tipg-staff")
project = pulumi.Config("gcp").require("project")


def staff_secret(suffix, version_setting):
    secret_id = construct_name(f"tipg-staff-{suffix}")
    version = staff_config.get_int(version_setting)
    if version is not None and version < 1:
        raise ValueError(f"tipg-staff:{version_setting} must be a positive version")
    # The command sends fresh bytes directly to Google. Only the version name
    # comes back into Pulumi state. Existing credentials survive disable/re-enable.
    resource = local.Command(
        secret_id,
        create='cd "$(git rev-parse --show-toplevel)" && python -m scripts.ensure_tipg_staff_secret',
        environment={
            "SECRET_PROJECT": project,
            "SECRET_ID": secret_id,
            "SECRET_VERSION": str(version) if version else "",
        },
    )
    ref = resource.stdout.apply(str.strip)
    gcp.secretmanager.SecretIamMember(
        construct_name(f"tipg-staff-{suffix}-deploy-access"),
        project=project,
        secret_id=secret_id,
        role="roles/secretmanager.secretAccessor",
        member="serviceAccount:git-cerulean-cloud@cerulean-338116.iam.gserviceaccount.com",
        opts=pulumi.ResourceOptions(depends_on=[resource]),
    )
    return ref


staff_service = None
staff_enabled = staff_config.get_bool("enabled")
if staff_enabled or staff_config.get("password-version"):
    staff_password_ref = staff_secret("db-password", "password-version")
    pulumi.export("tipg_staff_password_ref", staff_password_ref)

if staff_enabled:
    staff_key_ref = staff_secret("key", "key-version")
    pulumi.export("tipg_staff_key_ref", staff_key_ref)
    account = gcp.serviceaccount.Account(
        construct_name("cr-tipg-staff"),
        account_id=f"{stack}-tipg-staff",
        display_name="Read-only staff Cerulean API",
    )
    member = pulumi.Output.concat("serviceAccount:", account.email)
    dependencies = [
        gcp.projects.IAMMember(
            construct_name("cr-tipg-staff-cloudSqlClient"),
            project=project,
            role="roles/cloudsql.client",
            member=member,
        )
    ]
    staff_envs = envs(
        {
            "UVICORN_PORT": "8080",
            "TIPG_NAME": "Cerulean Staff API",
            "DATABASE_URL": pulumi.Output.concat(
                f"postgresql://{READER}@/",
                construct_name("database"),
                "?host=/cloudsql/",
                instance.connection_name,
            ),
            "DB_MAX_CONN_SIZE": "4",
            **catalog_settings,
            "TIPG_DB_SCHEMAS": '["public"]',
            "TIPG_DB_TABLES": json.dumps([f"public.{table}" for table in STAFF_TABLES]),
            "TIPG_DB_FUNCTIONS": "[]",
            "TIPG_TABLE_CONFIG__public_slick__GEOMCOL": "geometry",
            "TIPG_TABLE_CONFIG__public_slick__DATETIMECOL": "slick_timestamp",
            "TIPG_TABLE_CONFIG__public_hitl_slick__DATETIMECOL": "update_time",
            "TIPG_TABLE_CONFIG__public_orchestrator_run__DATETIMECOL": "inference_start_time",
            "TIPG_TABLE_CONFIG__public_historical_run__DATETIMECOL": "submission_start_time",
            "TIPG_TABLE_CONFIG__public_slick_to_source__DATETIMECOL": "create_time",
        }
    )
    for env_name, ref in (
        ("PGPASSWORD", staff_password_ref),
        ("TIPG_STAFF_KEY", staff_key_ref),
    ):
        # projects/PROJECT/secrets/NAME/versions/NUMBER
        secret = ref.apply(lambda name: name.split("/")[-3])
        version = ref.apply(lambda name: name.rsplit("/", 1)[1])
        dependencies.append(
            gcp.secretmanager.SecretIamMember(
                construct_name(
                    f"cr-tipg-staff-{env_name.lower().replace('_', '-')}-access"
                ),
                secret_id=secret,
                project=project,
                role="roles/secretmanager.secretAccessor",
                member=member,
            )
        )
        staff_envs.append(
            gcp.cloudrun.ServiceTemplateSpecContainerEnvArgs(
                name=env_name,
                value_from=gcp.cloudrun.ServiceTemplateSpecContainerEnvValueFromArgs(
                    secret_key_ref=gcp.cloudrun.ServiceTemplateSpecContainerEnvValueFromSecretKeyRefArgs(
                        name=secret, key=version
                    )
                ),
            )
        )
    staff_service = tipg_service(
        construct_name("cr-tipg-staff"),
        account,
        staff_envs,
        staff=True,
        depends_on=dependencies,
    )
    gcp.cloudrun.IamPolicy(
        construct_name("cr-tipg-staff-invoker"),
        location=staff_service.location,
        project=staff_service.project,
        service=staff_service.name,
        policy_data=noauth_iam_policy_data.policy_data,
    )
