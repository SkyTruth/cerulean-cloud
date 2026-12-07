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

    reader = "analyst@example.org"
    reader_grants = []

    class TiPGMocks(MyMocks):
        def new_resource(self, args):
            identifier, outputs = super().new_resource(args)
            if outputs.get("member") == f"user:{reader}":
                reader_grants.append(
                    (
                        args.typ,
                        outputs["project"],
                        outputs.get("secretId"),
                        outputs["role"],
                    )
                )
            if args.typ == "gcp:serviceaccount/account:Account":
                outputs["email"] = (
                    f"{outputs['accountId']}@test.iam.gserviceaccount.com"
                )
            if args.typ == "command:local:Command":
                env = outputs["environment"]
                assert env["SECRET_VERSION"] == ""
                assert env["SECRET_ID"] == "cerulean-cloud-test-tipg-staff-key"
                outputs["stdout"] = (
                    f"projects/{env['SECRET_PROJECT']}/secrets/{env['SECRET_ID']}"
                    "/versions/3\n"
                )
            return identifier, outputs

    pulumi.runtime.set_mocks(TiPGMocks(), project="cerulean-cloud", stack="test")
    config = {"gcp:project": "test-project", "gcp:region": "europe-west1"}
    with_staff = digest.startswith("b")
    if with_staff:
        config["tipg-staff:enabled"] = "true"
    config["tipg-staff:key-reader-emails"] = json.dumps([reader])
    pulumi.runtime.set_all_config(config)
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

        def check_template(template):
            container = template["spec"]["containers"][0]
            assert container["image"] == pinned_image
            assert not container.get("commands")
            settings = {e["name"]: e["value"] for e in container["envs"]}
            assert len(json.loads(settings["TIPG_DB_TABLES"])) == 12
            assert len(json.loads(settings["TIPG_DB_FUNCTIONS"])) == 5
            assert "public.slick" not in json.loads(settings["TIPG_DB_TABLES"])
            assert settings["DATABASE_URL"] == "postgresql://test"
            assert "TIPG_STAFF_KEY" not in settings

        public_check = module.default.template.apply(check_template)
        if not with_staff:
            assert module.staff_service is None
            return public_check

        def check_staff(template):
            container = template["spec"]["containers"][0]
            assert container["image"] == pinned_image
            assert container["commands"] == ["python"]
            assert "cerulean_cloud.cloud_run_tipg.staff:create_app" in container["args"]
            assert "--factory" in container["args"]
            settings = {e["name"]: e for e in container["envs"]}
            assert set(json.loads(settings["TIPG_DB_TABLES"]["value"])) == {
                f"public.{name}"
                for name in (
                    "slick",
                    "hitl_slick",
                    "slick_to_source",
                    "slick_to_aoi",
                    "source",
                    "source_vessel",
                    "source_infra",
                    "source_dark",
                    "source_natural",
                    "orchestrator_run",
                    "historical_run",
                    "trigger",
                )
            }
            assert settings["TIPG_DB_FUNCTIONS"]["value"] == "[]"
            assert settings["DATABASE_URL"]["value"] == "postgresql://test"
            assert "PGPASSWORD" not in settings
            ref = settings["TIPG_STAFF_KEY"].value_from.secret_key_ref
            assert ref.name == "cerulean-cloud-test-tipg-staff-key"
            assert ref.key == "3"

        return pulumi.Output.all(
            public_check, module.staff_service.template.apply(check_staff)
        )

    check_revision()
    expected_grant = (
        "gcp:secretmanager/secretIamMember:SecretIamMember",
        "test-project",
        "cerulean-cloud-test-tipg-staff-key",
        "roles/secretmanager.secretAccessor",
    )
    assert reader_grants == ([expected_grant] if with_staff else [])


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
