"""Inspect the opt-in resource graph without contacting a cloud provider."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


@pytest.mark.parametrize(
    "stack,observe",
    [("test", True), ("prod20240903", True), ("staging", False), ("staging", True)],
)
def test_observer_graph(stack, observe):
    # Keep Pulumi's process-global stack and mock monitor out of other tests.
    subprocess.run([sys.executable, __file__, stack, str(observe)], check=True)


def graph(stack, observe):
    import pulumi

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from stack.staging_restore import install

    resources = {}

    class Record(pulumi.runtime.Mocks):
        def new_resource(self, args):
            result = dict(args.inputs)
            result.setdefault("name", args.name)
            result["email"] = args.name + "@example.invalid"
            result["writerIdentity"] = "serviceAccount:sink@example.invalid"
            resources[args.typ, args.name] = result
            return args.name, result

        def call(self, args):
            raise AssertionError("unexpected provider lookup")

    pulumi.runtime.set_mocks(Record(), project="cerulean-cloud", stack=stack)
    image = (
        "europe-west1-docker.pkg.dev/my-project/images/staging-restore@sha256:"
        + "a" * 64
    )
    pulumi.runtime.set_all_config(
        {
            "gcp:project": "my-project",
            "gcp:region": "europe-west1",
            "staging-restore:observe": str(observe).lower(),
            "staging-restore:image": image,
            "staging-restore:notification-channel": "projects/my-project/notificationChannels/123",
            **{
                "staging-restore:" + s + "-account": s
                + "@my-project.iam.gserviceaccount.com"
                for s in ("preflight", "maintenance", "deploy")
            },
        }
    )
    connection = (
        "my-project:europe-west1:cerulean-cloud-staging-database-instance-abc123"
    )

    @pulumi.runtime.test
    def create():
        install(
            pulumi.Output.from_input(connection),
            "https://fixture.execute-api.eu-central-1.amazonaws.com",
        )

    create()
    if stack != "staging" or not observe:
        assert not resources
        return

    def one(kind):
        matching = [v for (k, _), v in resources.items() if k.endswith(":" + kind)]
        assert len(matching) == 1, kind
        return matching[0]

    job = resources["gcp:cloudrunv2/job:Job", "staging-restore"]
    template = job["template"]
    assert template["taskCount"] == template["parallelism"] == 1
    task = template["template"]
    assert task["maxRetries"] == 0 and "volumes" not in task
    assert task["containers"][0]["image"] == image
    assert {v["name"] for v in task["containers"][0]["envs"]} == {
        "CONNECTION",
        "CONTROL_BUCKET",
        "SUBSCRIPTION",
    }
    assert {
        v
        for (k, _), entry in resources.items()
        if k.endswith(":IAMCustomRole")
        for v in entry["permissions"]
    } == {
        "cloudsql.instances.get",
        "storage.objects.get",
        "storage.objects.create",
        "storage.objects.delete",
        "run.jobs.run",
        "run.executions.get",
        "workflows.executions.create",
    }
    assert one("TopicIAMBinding")["members"] == ["serviceAccount:sink@example.invalid"]
    log_filter = one("ProjectSink")["filter"]
    assert (
        'database_id="my-project:cerulean-cloud-staging-database-instance-abc123"'
        in log_filter
    )
    assert (
        'resourceName="projects/my-project/instances/cerulean-cloud-staging-database-instance-abc123"'
        in log_filter
    )
    assert 'methodName="cloudsql.instances.restoreBackup"' in log_filter
    assert one("Trigger")["location"] == "europe-west1"
    workflow = json.loads(one("Workflow")["sourceContents"])["main"]
    assert workflow["steps"][0]["observe"]["args"] == {
        "location": "europe-west1",
        "name": "namespaces/my-project/jobs/staging-restore",
        "body": {},
    }
    assert one("Bucket")["publicAccessPrevention"] == "enforced"
    bindings = {
        name: entry
        for (kind, name), entry in resources.items()
        if kind.endswith(":BucketIAMMember")
    }
    assert (
        "active" not in bindings["staging-restore-progress"]["condition"]["expression"]
    )
    assert (
        "approvals/"
        not in bindings["staging-restore-progress"]["condition"]["expression"]
    )


def test_staging_jobs_serialize_lock_and_deployment():
    maintenance = yaml.safe_load(
        Path(".github/workflows/database_maintenance.yml").read_text()
    )["jobs"]
    deploy = yaml.safe_load(Path(".github/workflows/test_and_deploy.yml").read_text())[
        "jobs"
    ]["deploy-staging"]
    for job in (maintenance["staging"], maintenance["preflight"], deploy):
        assert job["concurrency"] == "staging"
    assert maintenance["preflight"]["environment"] == "staging-refresh"
    preflight = str(maintenance["preflight"])
    assert (
        "STAGING_REFRESH_PASSWORD" not in preflight
        and "branch_db_tools" not in preflight
    )
    for path, mutation in (
        (
            ".github/workflows/database_maintenance.yml",
            "operation: ${{ inputs.operation }}",
        ),
        (".github/actions/deploy_infrastructure/action.yml", "command: up"),
    ):
        source = Path(path).read_text()
        assert source.index("scripts.staging_restore.operator guard") < source.index(
            mutation
        )


if __name__ == "__main__":
    graph(sys.argv[1], sys.argv[2] == "True")
