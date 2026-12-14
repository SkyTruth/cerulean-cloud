"""Protected GitHub entry points. No database drivers or Cloud SQL credentials."""

import json
import os
import sys
import time

from google.cloud import storage

from .control import Store, Target, preflight, unlocked


def main(action):
    env = os.environ
    store = Store(storage.Client().bucket(env["STAGING_RESTORE_BUCKET"]))
    # A missing bucket is not an unlocked target.
    config, _ = store.read("target")
    if not config or config["mode"] != "observe":
        raise ValueError("Missing observer configuration")
    target = Target.staging(config["connection"])
    if (
        env.get("STAGING_REFRESH_INSTANCE", config["connection"])
        != config["connection"]
    ):
        raise ValueError("STAGING control store target mismatch")
    if action == "guard":
        unlocked(store)
        return
    if (
        action != "preflight"
        or env["GITHUB_REF"] != "refs/heads/main"
        or env["GITHUB_RUN_ATTEMPT"] != "1"
        or env["RECOVERY_CONFIRMED"] != "true"
        or env["STAGING_REFRESH_INSTANCE"] != config["connection"]
    ):
        raise ValueError("Invalid STAGING preflight")
    refresh = preflight(
        store,
        target,
        env["BACKUP"],
        env["RESTORE_PRINCIPAL"],
        env["RECOVERY_POINT"],
        json.loads(env["SERVICE_STATE"]),
        time.time(),
    )
    print(
        f"Observation {refresh} locked. Isolation and bootstrap unproven. DO NOT RESTORE."
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
