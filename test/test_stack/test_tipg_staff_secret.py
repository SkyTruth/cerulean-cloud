from unittest.mock import Mock

import pytest
from google.api_core.exceptions import AlreadyExists
from google.cloud import secretmanager

from scripts.ensure_tipg_staff_secret import ensure_version


def test_initialize_and_retry_reuse_the_version():
    client = Mock(spec=secretmanager.SecretManagerServiceClient)
    name = "projects/test/secrets/staff/versions/1"
    version = secretmanager.SecretVersion(name=name, state="ENABLED")
    client.create_secret.side_effect = [None, AlreadyExists("exists")]
    client.list_secret_versions.side_effect = [[], [version]]
    client.add_secret_version.return_value = version

    assert ensure_version(client, "test", "staff") == name
    assert ensure_version(client, "test", "staff") == name
    client.add_secret_version.assert_called_once()
    token = client.add_secret_version.call_args.kwargs["payload"]["data"]
    assert len(bytes.fromhex(token.decode("ascii"))) == 32
    client.access_secret_version.assert_not_called()


def test_selecting_a_version_never_generates_or_reactivates_it():
    client = Mock(spec=secretmanager.SecretManagerServiceClient)
    name = "projects/test/secrets/staff/versions/4"
    client.get_secret_version.return_value = secretmanager.SecretVersion(
        name=name, state="ENABLED"
    )
    assert ensure_version(client, "test", "staff", "4") == name
    client.get_secret_version.assert_called_once_with(name=name)

    client.get_secret_version.return_value.state = "DISABLED"
    with pytest.raises(ValueError, match="disabled"):
        ensure_version(client, "test", "staff", "4")
    client.add_secret_version.assert_not_called()
    client.access_secret_version.assert_not_called()
