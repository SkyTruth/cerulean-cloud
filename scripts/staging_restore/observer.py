"""Fixed Cloud Run Job. No SQL, secret access, restore, or service controls."""

import json
import os
import time

import google.auth
from google.auth.transport.requests import AuthorizedSession
from google.cloud import storage

from .control import Rejected, Store, Target, observe


class Operations:
    def __init__(self, session, target):
        self.session = session
        self.url = (
            f"https://sqladmin.googleapis.com/v1/projects/{target.project}/operations"
        )
        self.instance = target.instance

    def get(self, operation):
        response = self.session.get(f"{self.url}/{operation}", timeout=10)
        response.raise_for_status()
        return response.json()

    def history(self):
        params = {"instance": self.instance, "maxResults": 500}
        for _ in range(20):
            response = self.session.get(self.url, params=params, timeout=10)
            response.raise_for_status()
            page = response.json()
            yield from page.get("items", [])
            if not page.get("nextPageToken"):
                return
            params["pageToken"] = page["nextPageToken"]
        raise Rejected("history_limit")


def report(state, started):
    phase = state["phase"]
    print(
        json.dumps(
            dict(
                severity="ERROR"
                if phase in ("BLOCKED", "UNARMED", "FAILED")
                else "INFO",
                phase=phase,
                operation=state.get("operation"),
                category=state.get("category"),
                seconds=round(time.monotonic() - started, 2),
            )
        ),
        flush=True,
    )


def run(started):
    env = os.environ
    target = Target.staging(env["CONNECTION"])
    store = Store(storage.Client().bucket(env["CONTROL_BUCKET"]))
    session = AuthorizedSession(
        google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])[
            0
        ]
    )
    api = Operations(session, target)
    # Apply the deadline even when pull stalls or there is no message at all.
    report(observe(store, target, api), started)
    # Eventarc wakes us. Read the messages directly from a second subscription
    # so neither the workflow caller nor a job override can supply evidence.
    url = "https://pubsub.googleapis.com/v1/" + env["SUBSCRIPTION"]
    response = session.post(url + ":pull", json={"maxMessages": 20}, timeout=45)
    response.raise_for_status()
    for delivery in response.json().get("receivedMessages", []):
        state = observe(store, target, api, delivery["message"])
        report(state, started)
        session.post(
            url + ":acknowledge", json={"ackIds": [delivery["ackId"]]}, timeout=10
        ).raise_for_status()


if __name__ == "__main__":
    started = time.monotonic()
    try:
        run(started)
    except Exception:
        report({"phase": "FAILED", "category": "observer_error"}, started)
        raise SystemExit(1) from None
