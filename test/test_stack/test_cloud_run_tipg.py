"""A changed image digest must change TiPG's Cloud Run revision template."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pulumi
import pytest


def _assert_tipg_revision_uses_image_digest(patch, digest):
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from test.test_stack.conftest import MyMocks

    from stack.tipg_staff_access import STAFF_TABLES

    policies = {}

    class TiPGMocks(MyMocks):
        def new_resource(self, args):
            identifier, outputs = super().new_resource(args)
            if args.typ == "gcp:cloudrun/iamPolicy:IamPolicy":
                policies[args.name] = json.loads(outputs["policyData"])
            return identifier, outputs

    pulumi.runtime.set_mocks(TiPGMocks(), project="cerulean-cloud", stack="test")
    with_staff = digest.startswith("b")
    pulumi.runtime.set_all_config(
        {
            "gcp:project": "test-project",
            "gcp:region": "europe-west1",
            "tipg-staff:enabled": str(with_staff).lower(),
            "tipg-staff:readers": '["domain:example.org"]',
        }
    )
    image_name = "europe-west1-docker.pkg.dev/test-project/images/tipg"
    pinned_image = f"{image_name}@sha256:{digest}"
    patch.setitem(
        sys.modules,
        "cloud_run_images",
        SimpleNamespace(
            cloud_run_tipg_image=SimpleNamespace(
                name=f"{image_name}:latest", repo_digest=pinned_image
            )
        ),
    )
    patch.setitem(
        sys.modules,
        "database",
        SimpleNamespace(
            instance=SimpleNamespace(
                connection_name="test-project:europe-west1:database"
            ),
            sql_instance_url="postgresql://test",
            route_env={"TEST_DB_ROUTE": "123_1"},
        ),
    )
    patch.setitem(
        sys.modules,
        "cloud_run_infer",
        SimpleNamespace(noauth_iam_policy_data=SimpleNamespace(policy_data="{}")),
    )
    patch.setitem(
        sys.modules,
        "utils",
        SimpleNamespace(construct_name=lambda name: f"cerulean-cloud-test-{name}"),
    )

    @pulumi.runtime.test
    def check_revision():
        path = root / "stack" / "cloud_run_tipg.py"
        spec = importlib.util.spec_from_file_location("tipg_deployment_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        def settings_for(template):
            assert template["spec"]["containers"][0]["image"] == pinned_image
            envs = template["spec"]["containers"][0]["envs"]
            settings = {env["name"]: env["value"] for env in envs}
            assert settings["TEST_DB_ROUTE"] == "123_1"
            return settings

        def check_template(template):
            settings = settings_for(template)
            assert json.loads(settings["TIPG_DB_SCHEMAS"]) == ["public", "api"]
            contract = (
                root
                / "docs/agent-skills/cerulean-investigation-maintenance/expected_contract.json"
            )
            collections = json.loads(settings["TIPG_DB_TABLES"]) + json.loads(
                settings["TIPG_DB_FUNCTIONS"]
            )
            assert (
                sorted(collections) == json.loads(contract.read_text())["collections"]
            )
            config = json.loads(settings["TIPG_TABLE_CONFIG"])
            for name in (
                "api_curated_slicks",
                "api_raw_detections",
                "api_source_associations",
            ):
                assert config[name] == {
                    "pk": "id",
                    "geomcol": "geometry",
                    "datetimecol": "slick_timestamp",
                }
            assert config["api_scene_inventory"] == {
                "pk": "id",
                "geomcol": "geometry",
                "datetimecol": "start_time",
            }

        def check_staff(template):
            settings = settings_for(template)
            tables = [f"public.{table}" for table in STAFF_TABLES]
            assert settings["TIPG_DB_TABLES"] == json.dumps(tables)
            assert settings["TIPG_DB_FUNCTIONS"] == "[]"
            assert settings["TIPG_CACHECONTROL"] == "private, no-store"

        if not with_staff:
            assert module.staff_service is None
            return module.default.template.apply(check_template)
        return pulumi.Output.all(
            module.default.template.apply(check_template),
            module.staff_service.template.apply(check_staff),
        )

    check_revision()
    staff_policy = policies.pop("cerulean-cloud-test-cr-tipg-staff-invoker", None)
    assert list(policies) == ["cerulean-cloud-test-cr-noauth-iam-policy-tipg"]
    deployer = (
        "serviceAccount:git-cerulean-cloud@cerulean-338116.iam.gserviceaccount.com"
    )
    members = ["domain:example.org", deployer]
    binding = {"role": "roles/run.invoker", "members": members}
    assert staff_policy == ({"bindings": [binding]} if with_staff else None)


@pytest.mark.parametrize("member", ["allUsers", "allAuthenticatedUsers"])
def test_staff_readers_refuse_public_members(member):
    from stack.tipg_staff_access import staff_invoker_members

    with pytest.raises(ValueError, match=member):
        staff_invoker_members(["domain:example.org", member])


@pytest.mark.parametrize("digest", ["a" * 64, "b" * 64])
def test_tipg_revision_uses_image_digest(digest):
    # Pulumi caches event-loop-bound globals; do not share them with pytest-asyncio.
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), digest],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    with pytest.MonkeyPatch.context() as patch:
        _assert_tipg_revision_uses_image_digest(patch, sys.argv[1])
