import base64
import json
import time

import cloud_function_asa
import cloud_run_tipg
import pulumi
import pulumi_gcp as gcp
from ci_access import function_build
from utils import construct_name, pulumi_create_zip

PATH_TO_SOURCE_CODE = "../cerulean_cloud/cloud_function_alerts"
resource_name = "cf-alerts"

stack = pulumi.get_stack()

# Create service account for this stack
service_account = gcp.serviceaccount.Account(
    construct_name(f"{resource_name}-service-account"),
    account_id=f"{stack}-{resource_name}",
    display_name="Service account for Slack alert function",
)

# Create bucket to store handler
bucket = gcp.storage.Bucket(
    construct_name(f"{resource_name}-bucket"),
    location=pulumi.Config("gcp").require("region"),
    labels={"pulumi": "true", "environment": stack},
)

# Create and zip package to be basis of CloudFunction
package = pulumi_create_zip(
    dir_to_zip=PATH_TO_SOURCE_CODE,
    zip_filepath="../cloud_function_alerts.zip",
)
archive = package.apply(lambda x: pulumi.FileAsset(x))

# Create the Cloud Storage object containing the zipped CloudFunction
source_archive_object = gcp.storage.BucketObject(
    construct_name(f"{resource_name}-source"),
    name=construct_name(f"{resource_name}-source-{time.time():f}"),
    bucket=bucket.name,
    source=archive,
)

# Define secret environment variables
slack_webhooks = {
    "key": "SLACK_ALERTS_WEBHOOK",
    "secret": pulumi.Config("alerts").require("keyname"),
    "version": "latest",
    "project_id": pulumi.Config("gcp").require("project"),
}

# Create the CloudFunction (v2)
fxn = gcp.cloudfunctionsv2.Function(
    construct_name(resource_name),
    name=construct_name(resource_name),
    location=pulumi.Config("gcp").require("region"),
    description="Cloud Function for Pipeline Failure Alerting",
    build_config=gcp.cloudfunctionsv2.FunctionBuildConfigArgs(
        **function_build(),
        runtime="python311",
        entry_point="main",
        source=gcp.cloudfunctionsv2.FunctionBuildConfigSourceArgs(
            storage_source=gcp.cloudfunctionsv2.FunctionBuildConfigSourceStorageSourceArgs(
                bucket=bucket.name,
                object=source_archive_object.name,
            ),
        ),
    ),
    service_config=gcp.cloudfunctionsv2.FunctionServiceConfigArgs(
        service_account_email=service_account.email if stack == "test" else None,
        max_instance_count=1,
        available_memory="128Mi",
        timeout_seconds=300,
        ingress_settings="ALLOW_INTERNAL_ONLY",
        environment_variables={
            **({"SLACK_ALERTS_WEBHOOK": ""} if stack == "test" else {}),
            "GCP_PROJECT": gcp.config.project,
            "TIPG_URL": cloud_run_tipg.default.statuses[0].url,
            "IS_DRY_RUN": pulumi.Config("cerulean-cloud").require("dryrun_alerts"),
            "ASA_SCHEDULER_JOB": pulumi.Output.all(
                cloud_function_asa.scheduler_job.project,
                cloud_function_asa.scheduler_job.region,
                cloud_function_asa.scheduler_job.name,
            ).apply(lambda a: f"projects/{a[0]}/locations/{a[1]}/jobs/{a[2]}"),
        },
        secret_environment_variables=[] if stack == "test" else [slack_webhooks],
    ),
)

# IAM entry for all users to invoke the function
invoker = gcp.cloudfunctionsv2.FunctionIamMember(
    construct_name(f"{resource_name}-invoker"),
    project=fxn.project,
    location=fxn.location,
    cloud_function=fxn.name,
    role="roles/cloudfunctions.invoker",
    member=pulumi.Output.concat("serviceAccount:", service_account.email),
    opts=pulumi.ResourceOptions(replace_on_changes=["member"]),
)

cloud_run_invoker = gcp.cloudrun.IamMember(
    construct_name(f"{resource_name}-cr-invoker"),
    service=fxn.name,
    location=fxn.location,
    role="roles/run.invoker",
    member=pulumi.Output.concat("serviceAccount:", service_account.email),
    opts=pulumi.ResourceOptions(replace_on_changes=["member"]),
)


http_target = gcp.cloudscheduler.JobHttpTargetArgs(
    http_method="GET",
    uri=fxn.service_config.uri,
    oidc_token=gcp.cloudscheduler.JobHttpTargetOidcTokenArgs(
        service_account_email=service_account.email,
    ),
)


job = gcp.cloudscheduler.Job(
    construct_name(f"{resource_name}-scheduler"),
    description="Run test daily",
    schedule="0 8 * * *",  # 8 AM
    time_zone="America/New_York",
    http_target=http_target,
    opts=pulumi.ResourceOptions(replace_on_changes=["schedule"]),
)

# Reads the ASA daily batch job's last attempt (check_asa_batch).
scheduler_viewer = gcp.projects.IAMMember(
    construct_name(f"{resource_name}-scheduler-viewer"),
    project=pulumi.Config("gcp").require("project"),
    role="roles/cloudscheduler.viewer",
    member=pulumi.Output.concat("serviceAccount:", service_account.email),
)

# Allow five 30 min attempts with 30 min between them, plus a 15 min buffer.
asa_batch_check = gcp.cloudscheduler.Job(
    construct_name(f"{resource_name}-asa-batch-scheduler"),
    description="Alert in Slack when the ASA daily batch failed",
    schedule="45 9 * * *",
    time_zone="Etc/UTC",
    http_target=gcp.cloudscheduler.JobHttpTargetArgs(
        http_method="POST",
        uri=fxn.service_config.uri,
        body=base64.b64encode(json.dumps({"check": "asa_batch"}).encode()).decode(),
        headers={"Content-Type": "application/json"},
        oidc_token=gcp.cloudscheduler.JobHttpTargetOidcTokenArgs(
            service_account_email=service_account.email,
        ),
    ),
)
