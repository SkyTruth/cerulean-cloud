"""A branch rollout may only change runtime URLs, never the managed database."""

import os
import subprocess
import sys
from pathlib import Path

import pulumi
import pytest


def routing_test():
    sys.path.insert(0, str(Path("stack").resolve()))

    class DatabaseMocks(pulumi.runtime.Mocks):
        def new_resource(self, args):
            outputs = dict(args.inputs)
            if args.typ == "gcp:sql/databaseInstance:DatabaseInstance":
                outputs["connectionName"] = "project:region:instance"
                outputs["ipAddresses"] = [{"type": "PRIVATE", "ipAddress": "10.0.0.1"}]
            return args.name + "_id", outputs

        def call(self, args):
            return {}

    pulumi.runtime.set_mocks(DatabaseMocks(), project="cerulean-cloud", stack="test")
    pulumi.runtime.set_all_config(
        {
            "gcp:region": "europe-west1",
            "db:postgres-version": "POSTGRES_18",
            "db:db-instance": "db-custom",
            "db:db-mem": "100",
            "db:db-work-mem": "100",
            "db:db-parallel-workers": "1",
            "db:db-worker-processes": "1",
            "db:deletion-protection": "true",
            "db:db-password": "original",
            "cerulean-cloud:dryrun_asa": "",
        }
    )

    @pulumi.runtime.test
    def check():
        import database

        def verify(values):
            shared = "cerulean-cloud-test-database"
            name = os.environ["TEST_BRANCH_DATABASE"]
            assert values[:2] == [shared, shared]
            for url in values[2:]:
                assert url.split("?")[0].endswith("/" + (name or shared))
                if name:
                    assert "cerulean_test_branch:" in url and shared not in url
                else:
                    assert f"{shared}:original@" in url
            assert database.dry_run("dryrun_asa") == ("True" if name else "")

        return pulumi.Output.all(
            database.database.name,
            database.users.name,
            database.sql_instance_url,
            database.sql_instance_url_alembic,
            database.sql_instance_url_with_asyncpg,
            database.sql_instance_url_with_ip,
            database.sql_instance_url_with_ip_asyncpg,
        ).apply(verify)

    check()


@pytest.mark.parametrize("name", ["", "ceru_test_428_1"])
def test_database_routing(name):
    # Each Pulumi program needs a clean runtime and event loop.
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        env=dict(os.environ, TEST_BRANCH_DATABASE=name, TEST_BRANCH_PASSWORD="x" * 32),
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    routing_test()
