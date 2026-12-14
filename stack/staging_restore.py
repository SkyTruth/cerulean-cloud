"""Opt-in observation only. No connection, SQL user, secrets, or restore privileges."""

import json
import re

import pulumi
import pulumi_gcp as gcp

NAME = "staging-restore"


def log_filter(project, instance):
    return f'''log_id("cloudaudit.googleapis.com/activity")
resource.type="cloudsql_database"
resource.labels.database_id="{project}:{instance}"
protoPayload.serviceName="cloudsql.googleapis.com"
protoPayload.methodName="cloudsql.instances.restoreBackup"
protoPayload.resourceName="projects/{project}/instances/{instance}"
(operation.first=true OR operation.last=true)'''


def install(connection, endpoint):
    if pulumi.get_stack() != "staging":
        return
    config = pulumi.Config(NAME)
    if not config.get_bool("observe"):
        return
    project = pulumi.Config("gcp").require("project")
    region = pulumi.Config("gcp").require("region")
    image = config.require("image")
    if not re.fullmatch(
        re.escape(f"{region}-docker.pkg.dev/{project}/")
        + r"[a-z0-9-]+/staging-restore@sha256:[0-9a-f]{64}",
        image,
    ):
        raise ValueError("Pin the reviewed STAGING observer image by digest")
    channel = config.require("notification-channel")
    reviewer = config.require("preflight-account")
    maintenance = config.require("maintenance-account")
    deploy = config.require("deploy-account")
    if len({reviewer, maintenance, deploy}) != 3 or any(
        not re.fullmatch(
            r"[a-z0-9-]+@" + re.escape(project) + r"[.]iam[.]gserviceaccount[.]com", s
        )
        for s in (reviewer, maintenance, deploy)
    ):
        raise ValueError("Expected separate project service accounts")

    def instance_id(value):
        p, r, i = value.split(":")
        if (p, r) != (project, region) or not re.fullmatch(
            "cerulean-cloud-staging-database-instance-[a-z0-9-]+", i
        ):
            raise ValueError("Unexpected STAGING connection")
        return i

    instance = connection.apply(instance_id)

    def account(suffix):
        name = f"{NAME}-{suffix}"
        return gcp.serviceaccount.Account(name, account_id=name, project=project)

    trigger, coordinator, worker = map(account, ["trigger", "workflow", "observer"])

    def member(email):
        return pulumi.Output.concat("serviceAccount:", email)

    def role(suffix, permissions):
        return gcp.projects.IAMCustomRole(
            f"{NAME}-{suffix}",
            project=project,
            role_id=f"stagingRestore{suffix}",
            title=f"STAGING restore {suffix}",
            permissions=permissions,
        ).name

    bucket = gcp.storage.Bucket(
        NAME,
        project=project,
        location=region,
        uniform_bucket_level_access=True,
        public_access_prevention="enforced",
        opts=pulumi.ResourceOptions(protect=True),
    )
    pulumi.export("staging_restore_bucket", bucket.name)
    gcp.storage.BucketObject(
        NAME + "-target",
        bucket=bucket.name,
        name="target",
        content=pulumi.Output.json_dumps(
            dict(mode="observe", connection=connection, tile_endpoint=endpoint)
        ),
    )

    read = role("Read", ["storage.objects.get"])
    replace = role("Progress", ["storage.objects.create", "storage.objects.delete"])

    def grant(label, identity, access, *paths):
        def condition(bucket_name):
            prefix = f"projects/_/buckets/{bucket_name}/objects/"
            return " || ".join(
                f"resource.name.startsWith('{prefix}{path}')"
                if path.endswith("/")
                else f"resource.name == '{prefix}{path}'"
                for path in paths
            )

        gcp.storage.BucketIAMMember(
            f"{NAME}-{label}",
            bucket=bucket.name,
            member=member(identity),
            role=access,
            condition=dict(title=label, expression=bucket.name.apply(condition)),
        )

    for label, identity in [
        ("deploy", deploy),
        ("maintenance", maintenance),
        ("preflight", reviewer),
    ]:
        grant(label, identity, read, "active", "target")
    grant("review", reviewer, "roles/storage.objectCreator", "active", "approvals/")
    grant("observe", worker.email, read, "active", "approvals/", "claims/", "progress/")
    grant("claim", worker.email, "roles/storage.objectCreator", "claims/")
    grant("progress", worker.email, replace, "progress/")

    # operations.get and instance-filtered list must work under this condition
    # in rehearsal. A denied call blocks observation. Never broaden to list all.
    gcp.projects.IAMMember(
        NAME + "-metadata",
        project=project,
        member=member(worker.email),
        role=role("Metadata", ["cloudsql.instances.get"]),
        condition=dict(
            title=NAME,
            expression=instance.apply(
                lambda i: f"resource.service == 'sqladmin.googleapis.com' && resource.name == 'projects/{project}/instances/{i}'"
            ),
        ),
    )

    topic = gcp.pubsub.Topic(NAME, project=project)
    subscription = gcp.pubsub.Subscription(
        NAME,
        project=project,
        topic=topic.id,
        expiration_policy=dict(ttl=""),
        ack_deadline_seconds=300,
        message_retention_duration="86400s",
    )
    gcp.pubsub.SubscriptionIAMMember(
        NAME,
        project=project,
        subscription=subscription.name,
        role="roles/pubsub.subscriber",
        member=member(worker.email),
    )
    sink = gcp.logging.ProjectSink(
        NAME,
        project=project,
        unique_writer_identity=True,
        destination=pulumi.Output.concat("pubsub.googleapis.com/", topic.id),
        filter=instance.apply(lambda i: log_filter(project, i)),
        opts=pulumi.ResourceOptions(depends_on=[subscription]),
    )
    gcp.pubsub.TopicIAMBinding(
        NAME,
        project=project,
        topic=topic.name,
        role="roles/pubsub.publisher",
        members=[sink.writer_identity],
    )

    job = gcp.cloudrunv2.Job(
        NAME,
        project=project,
        name=NAME,
        location=region,
        template=dict(
            task_count=1,
            parallelism=1,
            template=dict(
                service_account=worker.email,
                max_retries=0,
                timeout="240s",
                containers=[
                    dict(
                        image=image,
                        envs=[
                            dict(name="CONNECTION", value=connection),
                            dict(name="CONTROL_BUCKET", value=bucket.name),
                            dict(name="SUBSCRIPTION", value=subscription.id),
                        ],
                    )
                ],
            ),
        ),
    )
    invoke = gcp.cloudrunv2.JobIamMember(
        NAME,
        project=project,
        location=region,
        name=job.name,
        role=role("Invoke", ["run.jobs.run", "run.executions.get"]),
        member=member(coordinator.email),
    )

    # Workflows' Run connector waits for the execution. No event data, overrides,
    # credentials or SQL are passed to the job. The pull subscription is durable.
    workflow = gcp.workflows.Workflow(
        NAME,
        project=project,
        region=region,
        name=NAME,
        service_account=coordinator.id,
        source_contents=json.dumps(
            {
                "main": {
                    "params": ["event"],
                    "steps": [
                        {
                            "observe": {
                                "call": "googleapis.run.v1.namespaces.jobs.run",
                                "args": {
                                    "name": f"namespaces/{project}/jobs/{NAME}",
                                    "location": region,
                                    "body": {},
                                },
                                "connector_params": {"timeout": 360},
                            }
                        }
                    ],
                }
            }
        ),
        opts=pulumi.ResourceOptions(depends_on=[invoke]),
    )
    # Workflows supports tag-based IAM. Grant execution creation only on the
    # workflow with this dedicated tag, and never grant execution read access.
    key = gcp.tags.TagKey(NAME, parent=f"projects/{project}", short_name=NAME)
    value = gcp.tags.TagValue(NAME, parent=key.id, short_name="dispatch")
    tagged = gcp.tags.LocationTagBinding(
        NAME,
        parent=pulumi.Output.concat("//workflows.googleapis.com/", workflow.id),
        tag_value=value.id,
        location=region,
    )
    dispatch = gcp.projects.IAMMember(
        NAME + "-dispatch",
        project=project,
        member=member(trigger.email),
        role=role("Dispatch", ["workflows.executions.create"]),
        condition=dict(
            title=NAME,
            expression=pulumi.Output.concat(
                "resource.matchTagId('", key.id, "', '", value.id, "')"
            ),
        ),
        opts=pulumi.ResourceOptions(depends_on=[tagged]),
    )
    gcp.eventarc.Trigger(
        NAME,
        project=project,
        location=region,
        matching_criterias=[
            dict(
                attribute="type", value="google.cloud.pubsub.topic.v1.messagePublished"
            )
        ],
        transport=dict(pubsub=dict(topic=topic.id)),
        destination=dict(workflow=workflow.id),
        service_account=trigger.email,
        opts=pulumi.ResourceOptions(depends_on=[dispatch]),
    )

    # Independent of Eventarc/Workflows. Reconcile pending messages and timeouts
    # even after a lost delivery or a job that dies without acknowledging.
    watchdog = gcp.cloudscheduler.Job(
        NAME + "-watchdog",
        project=project,
        region=region,
        schedule="*/5 * * * *",
        http_target=dict(
            http_method="POST",
            uri=pulumi.Output.concat("https://run.googleapis.com/v2/", job.id, ":run"),
            oauth_token=dict(service_account_email=coordinator.email),
        ),
        opts=pulumi.ResourceOptions(depends_on=[invoke]),
    )
    gcp.monitoring.AlertPolicy(
        NAME,
        project=project,
        display_name="STAGING restore needs review",
        notification_channels=[channel],
        combiner="OR",
        alert_strategy=dict(notification_rate_limit=dict(period="300s")),
        conditions=[
            dict(
                display_name="Restore observer error",
                condition_matched_log=dict(
                    filter=watchdog.name.apply(
                        lambda scheduler: f'severity>=ERROR AND ((resource.type="cloud_run_job" AND resource.labels.job_name="{NAME}") '
                        f'OR (resource.type="cloud_scheduler_job" AND resource.labels.job_id="{scheduler}") '
                        f'OR (resource.type="workflows.googleapis.com/Workflow" AND resource.labels.workflow_id="{NAME}"))'
                    )
                ),
            )
        ],
    )
