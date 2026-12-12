"""Branch code must not acquire release privileges through a service it updates."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from stack import utils


@pytest.mark.parametrize("stack", ["test", "staging", "prod20240903"])
def test_runtime_roles(monkeypatch, stack):
    # The ASA function also ships a module named utils.
    monkeypatch.setitem(sys.modules, "utils", utils)
    from stack import ci_access

    monkeypatch.setattr(ci_access.pulumi, "get_stack", lambda: stack)
    monkeypatch.setattr(ci_access.pulumi.Config, "require", lambda _, key: "example")
    monkeypatch.setattr(ci_access, "construct_name", str)
    monkeypatch.setattr(
        ci_access.pulumi.Output, "concat", lambda *parts: "".join(parts)
    )
    project, secret, queue = Mock(), Mock(), Mock()
    monkeypatch.setattr(ci_access.gcp.projects, "IAMMember", project)
    monkeypatch.setattr(ci_access.gcp.secretmanager, "SecretIamMember", secret)
    monkeypatch.setattr(ci_access.gcp.cloudtasks, "QueueIamMember", queue)
    ci_access.runtime_access(
        SimpleNamespace(email="worker@example.org"),
        {"reader": "roles/secretmanager.secretAccessor"},
        secrets=[("key", "test-key")],
        queues=[("enqueue", SimpleNamespace(name="test-queue", location="example"))],
    )
    if stack == "test":
        project.assert_not_called()
        assert secret.call_args.kwargs["secret_id"] == "test-key"
        assert queue.call_args.kwargs["name"] == "test-queue"
        assert "cerulean-test-build@" in ci_access.function_build()["service_account"]
    else:
        project.assert_called_once()
        secret.assert_not_called()
        queue.assert_not_called()
        assert not ci_access.function_build()
        assert ci_access.TEST_DEPLOYER not in ci_access.run_policy(["allUsers"])


def test_preview_skips_secret_lookup(monkeypatch):
    monkeypatch.setattr(utils.pulumi.runtime, "is_dry_run", lambda: True)
    monkeypatch.setattr(utils.pulumi.Config, "require", lambda _, key: "test-key")
    monkeypatch.setattr(utils.pulumi.Output, "secret", lambda value: value)
    lookup = Mock()
    monkeypatch.setattr(utils.gcp.secretmanager, "get_secret_version_output", lookup)
    assert utils.api_secret("keyname") is utils.pulumi.UNKNOWN
    lookup.assert_not_called()
