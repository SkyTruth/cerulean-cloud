"""One immutable observation request and one generation-checked journal per refresh.

The bucket is dedicated to a single instance. Only the protected workflow can
create active/approval objects. The observer cannot remove the lock or arm SQL.
"""

import base64
import json
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime

from google.api_core.exceptions import PreconditionFailed

OPERATION = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}")
SERVICES = {
    "tipg",
    "staff",
    "orchestrator",
    "ui",
    "tagged",
    "pools",
    "intake",
    "historical",
    "scene_queue",
    "historical_queue",
    "asa_queue",
    "asa_scheduler",
    "backlog_scheduler",
    "alert_scheduler",
    "batch_alert_scheduler",
}
WINDOW = 2 * 3600


class Rejected(ValueError):
    """Only fixed categories from our own checks may be emitted."""


@dataclass(frozen=True)
class Target:
    project: str
    instance: str

    @classmethod
    def staging(cls, connection):
        project, region, instance = connection.split(":")
        if (
            not re.fullmatch(
                r"cerulean-cloud-staging-database-instance-[a-z0-9-]+", instance
            )
            or not region
            or not project
        ):
            raise Rejected("invalid_target")
        return cls(project, instance)

    @property
    def resource(self):
        return f"projects/{self.project}/instances/{self.instance}"


class Store:
    def __init__(self, bucket):
        self.bucket = bucket

    def read(self, key):
        blob = self.bucket.get_blob(key, timeout=15)
        if blob is None:
            return None, 0
        return json.loads(
            blob.download_as_bytes(if_generation_match=blob.generation, timeout=15)
        ), blob.generation

    def write(self, key, value, generation=0):
        blob = self.bucket.blob(key)
        blob.upload_from_string(
            json.dumps(value),
            content_type="application/json",
            if_generation_match=generation,
            timeout=15,
        )
        return blob.generation


def unlocked(store):
    if store.read("active")[1]:
        raise Rejected("STAGING restore lock held")


def preflight(store, target, backup, principal, recovery, state, now):
    """Record reviewer-supplied metadata only. Never attest isolation."""
    unlocked(store)
    pattern = re.escape(f"projects/{target.project}/backups/") + r"[a-zA-Z0-9_-]{1,128}"
    if (
        not all(re.fullmatch(pattern, x) for x in (backup, recovery))
        or backup == recovery
    ):
        raise Rejected("backup_resource")
    if not re.fullmatch(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9.-]+", principal):
        raise Rejected("principal")
    if (
        not isinstance(state, dict)
        or set(state) != SERVICES
        or any(type(v) is not bool for v in state.values())
    ):
        raise Rejected("service_inventory")
    refresh = uuid.uuid4().hex
    approval = dict(
        refresh=refresh,
        target=target.resource,
        backup=backup,
        recovery=recovery,
        principal=principal,
        start=now,
        expires=now + WINDOW,
        enabled=state,
        mode="observe",
    )
    store.write("approvals/" + refresh, approval)
    store.write("active", {"refresh": refresh})
    return refresh


def timestamp(value):
    if not isinstance(value, str) or not value.endswith("Z"):
        raise Rejected("timestamp")
    return datetime.fromisoformat(value).timestamp()


def evidence(message, target, approval, now):
    """Decode one message from the sink-only pull subscription, never workflow args."""
    log = json.loads(base64.b64decode(message["data"], validate=True))
    resource, payload, op = log["resource"], log["protoPayload"], log["operation"]
    if (
        log["logName"]
        != f"projects/{target.project}/logs/cloudaudit.googleapis.com%2Factivity"
        or resource["type"] != "cloudsql_database"
        or resource["labels"]["database_id"] != f"{target.project}:{target.instance}"
        or payload["serviceName"] != "cloudsql.googleapis.com"
        or payload["methodName"] != "cloudsql.instances.restoreBackup"
        or payload["resourceName"] != target.resource
        or not OPERATION.fullmatch(op["id"])
    ):
        raise Rejected("event_target")
    first, last = op.get("first", False), op.get("last", False)
    when = timestamp(log["timestamp"])
    if type(first) is not bool or type(last) is not bool or not (first or last):
        raise Rejected("event_flags")
    if not approval["start"] <= when <= now < approval["expires"]:
        raise Rejected("event_window")
    status = payload.get("status", {})
    if status != {} and (status != {"code": 0} or type(status["code"]) is not int):
        raise Rejected("restore_status")
    if first:
        body = payload["request"]["body"]
        if (
            payload["authenticationInfo"]["principalEmail"] != approval["principal"]
            or body["backup"] != approval["backup"]
            or "restoreBackupContext" in body
            or "backupdrBackup" in body
        ):
            raise Rejected("source_mismatch")
    return op["id"], when if first else None, when if last else None


def fresh(api, target, approval, operation, now):
    """Verify the operation itself AND all pages of the target's restore history."""
    result = api.get(operation)
    if (
        result["name"] != operation
        or result["targetProject"] != target.project
        or result["targetId"] != target.instance
        or result["operationType"] != "RESTORE_VOLUME"
        or result["status"] != "DONE"
        or result.get("error")
        or result.get("user", approval["principal"]) != approval["principal"]
        or not approval["start"]
        <= timestamp(result["insertTime"])
        <= timestamp(result["endTime"])
        <= now
        < approval["expires"]
    ):
        raise Rejected("operation_mismatch")
    seen = False
    for other in api.history():
        if (
            other["targetProject"] != target.project
            or other["targetId"] != target.instance
        ):
            raise Rejected("wrong_history")
        if other["operationType"] != "RESTORE_VOLUME":
            continue
        if other["name"] == operation:
            if other != result:
                raise Rejected("inconsistent_history")
            seen = True
        elif (
            other["status"] != "DONE"
            or timestamp(other["endTime"]) >= approval["start"]
        ):
            raise Rejected("competing_restore")
    if not seen:
        raise Rejected("missing_history")


def observe(store, target, api, message=None, clock=time.time):
    """Fold deliveries or a watchdog tick. A conflict always re-reads both records."""
    for _ in range(5):
        try:
            active, generation = store.read("active")
            if not generation:
                return {"phase": "UNARMED" if message is not None else "IDLE"}
            refresh = active["refresh"]
            approval, _ = store.read("approvals/" + refresh)
            if (
                approval["target"] != target.resource
                or approval["refresh"] != refresh
                or approval["mode"] != "observe"
            ):
                raise Rejected("approval_mismatch")
            key = "progress/" + refresh
            state, version = store.read(key)
            before = state.copy() if version else None
            if not version:
                state = {"phase": "OBSERVING"}
            if state["phase"] == "BLOCKED":
                return state
            now = clock()
            try:
                if now >= approval["expires"]:
                    raise Rejected("window_expired")
                if message is not None:
                    operation, first, last = evidence(message, target, approval, now)
                    if state.setdefault("operation", operation) != operation:
                        raise Rejected("second_restore")
                    for flag, when in (("first", first), ("last", last)):
                        if when is not None and state.setdefault(flag, when) != when:
                            raise Rejected("conflicting_event")
                if "first" in state and "last" in state:
                    if state["last"] < state["first"]:
                        raise Rejected("event_order")
                    operation = state["operation"]
                    if not OPERATION.fullmatch(operation):
                        raise Rejected("invalid_operation")
                    fresh(api, target, approval, operation, clock())
                    if clock() >= approval["expires"]:
                        raise Rejected("window_expired")
                    claim = "claims/" + operation
                    owner, held = store.read(claim)
                    if not held:
                        store.write(claim, active)
                    elif owner != active:
                        raise Rejected("stale_claim")
                    state["phase"] = "OBSERVED"
            except PreconditionFailed:
                raise
            except Exception as error:
                # Never persist arbitrary exceptions, API bodies or log entries.
                category = (
                    str(error) if isinstance(error, Rejected) else "invalid_evidence"
                )
                state.update(phase="BLOCKED", category=category)
            if store.read("active") != (active, generation):
                raise Rejected("superseded")
            if state != before:
                store.write(key, state, version)
            return state
        except PreconditionFailed:
            continue
    raise RuntimeError("contention")
