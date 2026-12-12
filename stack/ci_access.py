"""Permissions shared by the Pulumi deployment and TEST workloads."""

import json

import pulumi
import pulumi_gcp as gcp
from utils import construct_name

TEST_DEPLOYER = (
    "serviceAccount:cerulean-test-deploy@cerulean-338116.iam.gserviceaccount.com"
)


def run_policy(invokers):
    # IamPolicy replaces the whole service policy, including the deployer's access.
    bindings = [{"role": "roles/run.invoker", "members": invokers}]
    if pulumi.get_stack() == "test":
        bindings.append({"role": "roles/run.developer", "members": [TEST_DEPLOYER]})
    return json.dumps({"bindings": bindings})


def function_build():
    if pulumi.get_stack() != "test":
        return {}
    project = pulumi.Config("gcp").require("project")
    region = pulumi.Config("gcp").require("region")
    return {
        "service_account": f"projects/{project}/serviceAccounts/cerulean-test-build@{project}.iam.gserviceaccount.com",
        "docker_repository": f"projects/{project}/locations/{region}/repositories/cerulean-cloud-images-test-registry",
    }


def runtime_access(account, roles, *, secrets=(), queues=(), sql_binding=None):
    """Keep existing release bindings. Give TEST access to named resources only."""
    project = pulumi.Config("gcp").require("project")
    member = pulumi.Output.concat("serviceAccount:", account.email)
    if pulumi.get_stack() != "test":
        return [
            gcp.projects.IAMMember(
                construct_name(name), project=project, role=role, member=member
            )
            for name, role in roles.items()
        ]

    grants = []
    for name, secret in secrets:
        grants.append(
            gcp.secretmanager.SecretIamMember(
                construct_name(name),
                secret_id=secret,
                role="roles/secretmanager.secretAccessor",
                member=member,
            )
        )
    for name, queue in queues:
        grants.append(
            gcp.cloudtasks.QueueIamMember(
                construct_name(name),
                name=queue.name,
                location=queue.location,
                role="roles/cloudtasks.enqueuer",
                member=member,
            )
        )
    if sql_binding:
        from database import instance

        grants.append(
            gcp.projects.IAMMember(
                construct_name(sql_binding),
                project=project,
                role="roles/cloudsql.client",
                member=member,
                condition=gcp.projects.IAMMemberConditionArgs(
                    title="OnlyTestDatabase",
                    expression=pulumi.Output.concat(
                        "resource.name == 'projects/",
                        project,
                        "/instances/",
                        instance.name,
                        "'",
                    ),
                ),
            )
        )
    return grants
