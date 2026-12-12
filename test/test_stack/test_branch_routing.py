"""Exercise both Pulumi routes without changing the managed database or login."""

import os
import subprocess
import sys
from pathlib import Path

import pulumi
import pytest


@pytest.mark.parametrize("name", ["", "ceru_test_428_1"])
def test_database_routing(name):
    # Each Pulumi program needs its own event loop.
    env = dict(os.environ, TEST_BRANCH_DATABASE=name, TEST_BRANCH_PASSWORD="x" * 32)
    subprocess.run(
        [sys.executable, "-m", "test.test_stack.test_branch_routing"],
        env=env,
        check=True,
        timeout=30,
    )


if __name__ == "__main__":
    from test.test_stack.conftest import MyMocks

    class DatabaseMocks(MyMocks):
        def new_resource(self, args):
            if args.typ == "gcp:sql/databaseInstance:DatabaseInstance":
                args.inputs.update(
                    connectionName="project:region:db",
                    ipAddresses=[dict(type="PRIVATE", ipAddress="10.0.0.1")],
                )
            return super().new_resource(args)

    pulumi.runtime.set_mocks(DatabaseMocks(), project="cerulean-cloud", stack="test")
    import yaml

    config = yaml.safe_load(Path("stack/stack_config/Pulumi.test.yaml").read_text())[
        "config"
    ]
    pulumi.runtime.set_all_config(
        {k: str(v) for k, v in config.items() if not isinstance(v, (dict, list))}
        | {"db:db-password": "original", "cerulean-cloud:dryrun_asa": ""}
    )

    @pulumi.runtime.test
    def check():
        import database as db

        def verify(values):
            shared = "cerulean-cloud-test-database"
            branch = os.environ["TEST_BRANCH_DATABASE"]
            assert values[:2] == [shared, shared]
            assert db.dry_run("dryrun_asa") == ("True" if branch else "")
            assert len(values) == 7
            for url in values[2:]:
                assert url.split("?")[0].endswith("/" + (branch or shared))
                assert (
                    "cerulean_test_branch:" if branch else f"{shared}:original@"
                ) in url

        urls = [v for k, v in vars(db).items() if k.startswith("sql_instance_url")]
        return pulumi.Output.all(db.database.name, db.users.name, *urls).apply(verify)

    check()
