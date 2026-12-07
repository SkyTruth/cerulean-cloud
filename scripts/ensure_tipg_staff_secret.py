"""Initialize a staff credential in Secret Manager and print only its version name."""

import os
import secrets

from google.api_core.exceptions import AlreadyExists
from google.cloud import secretmanager


def ensure_version(client, project, secret_id, version=None):
    parent = f"projects/{project}"
    name = f"{parent}/secrets/{secret_id}"
    if version:
        selected = client.get_secret_version(name=f"{name}/versions/{version}")
    else:
        try:
            client.create_secret(
                parent=parent,
                secret_id=secret_id,
                secret={"replication": {"automatic": {}}},
            )
        except AlreadyExists:
            pass
        # Newest first. A retry after a successful write must reuse that version.
        selected = next(iter(client.list_secret_versions(parent=name)), None)
        if selected is None:
            selected = client.add_secret_version(
                parent=name, payload={"data": secrets.token_hex(32).encode("ascii")}
            )

    if selected.state != secretmanager.SecretVersion.State.ENABLED:
        raise ValueError(
            f"Staff secret version is disabled or destroyed: {selected.name}"
        )
    return selected.name


if __name__ == "__main__":
    print(
        ensure_version(
            secretmanager.SecretManagerServiceClient(),
            os.environ["SECRET_PROJECT"],
            os.environ["SECRET_ID"],
            os.environ.get("SECRET_VERSION"),
        )
    )
