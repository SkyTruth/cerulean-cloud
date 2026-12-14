"""Synthetic audit and Cloud SQL evidence. No ADC or network calls."""

import base64
import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
from threading import Lock
from unittest.mock import Mock

import pytest
from google.api_core.exceptions import PreconditionFailed

from scripts.staging_restore import control
from scripts.staging_restore.observer import Operations, report

TARGET = control.Target("my-project", "cerulean-cloud-staging-database-instance-123")
BACKUP = "projects/my-project/backups/abc-123"
PRINCIPAL = "operator@example.invalid"
OP = "restore-01"
NOW = 1800000000
STATE = {
    s: s not in ("staff", "historical_queue", "alert_scheduler")
    for s in control.SERVICES
}


def ts(offset):
    return (
        datetime.fromtimestamp(NOW + offset, timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )


class Memory:
    def __init__(self):
        self.records = {}
        self.lock = Lock()

    def read(self, key):
        with self.lock:
            return deepcopy(self.records.get(key, (None, 0)))

    def write(self, key, value, generation=0):
        with self.lock:
            if self.records.get(key, (None, 0))[1] != generation:
                raise PreconditionFailed("stale")
            self.records[key] = (deepcopy(value), generation + 1)


class API:
    def __init__(self):
        self.operation = dict(
            name=OP,
            targetProject=TARGET.project,
            targetId=TARGET.instance,
            operationType="RESTORE_VOLUME",
            status="DONE",
            insertTime=ts(-30),
            endTime=ts(-10),
        )

    def get(self, op):
        return self.operation

    def history(self):
        return [self.operation]


def event(
    first=True,
    last=True,
    op=OP,
    backup=BACKUP,
    principal=PRINCIPAL,
    offset=None,
    **payload,
):
    log = dict(
        logName="projects/my-project/logs/cloudaudit.googleapis.com%2Factivity",
        timestamp=ts(offset if offset is not None else (-30 if first else -10)),
        resource=dict(
            type="cloudsql_database",
            labels=dict(database_id=f"{TARGET.project}:{TARGET.instance}"),
        ),
        operation=dict(id=op, first=first, last=last),
        protoPayload=dict(
            serviceName="cloudsql.googleapis.com",
            methodName="cloudsql.instances.restoreBackup",
            resourceName=TARGET.resource,
        ),
    )
    data = log["protoPayload"]
    if first:
        data.update(
            authenticationInfo=dict(principalEmail=principal),
            request=dict(body=dict(backup=backup)),
        )
    data.update(payload)
    return {"data": base64.b64encode(json.dumps(log).encode()).decode()}


def request(store):
    return control.preflight(
        store,
        TARGET,
        BACKUP,
        PRINCIPAL,
        "projects/my-project/backups/recovery",
        STATE,
        NOW - 60,
    )


def delivery(store, api, message=None, now=NOW):
    return control.observe(store, TARGET, api, message, lambda: now)


def test_lock_and_watchdog():
    store, api = Memory(), API()
    assert delivery(store, api, event())["phase"] == "UNARMED"
    assert not store.records
    request(store)
    with pytest.raises(ValueError, match="lock held"):
        request(store)
    assert delivery(store, api, event(last=False))["phase"] == "OBSERVING"
    assert (
        delivery(store, api, now=NOW + control.WINDOW)["category"] == "window_expired"
    )
    assert delivery(store, api, event())["phase"] == "BLOCKED"
    with pytest.raises(ValueError, match="lock held"):
        control.unlocked(store)


@pytest.mark.parametrize("first", [True, False])
def test_order_and_parallel_delivery(first):
    store, api = Memory(), API()
    refresh = request(store)
    msg = event(first, not first)
    assert delivery(store, api, msg)["phase"] == "OBSERVING"
    with ThreadPoolExecutor(4) as pool:
        results = list(
            pool.map(lambda _: delivery(store, api, event(not first, first)), range(4))
        )
    assert {r["phase"] for r in results} == {"OBSERVED"}
    # Neither watchdog ticks nor duplicates should query the API or write again.
    for message in (None, msg):
        assert (
            delivery(store, None, message, NOW + control.WINDOW)["phase"] == "OBSERVED"
        )
    assert store.read("progress/" + refresh)[1] == 2
    assert delivery(store, api, event(op="new"))["phase"] == "BLOCKED"


@pytest.mark.parametrize(
    "message",
    [
        event(backup=None),
        event(request={}),
        event(backup="projects/my-project/backups/recovery"),
        event(principal="other"),
        event(status={"code": 9}),
        event(offset=10),
        event(methodName="cloudsql.instances.clone"),
        event(methodName="cloudsql.instances.import"),
        event(methodName="cloudsql.instances.pointInTimeRestore"),
        event(resourceName=TARGET.resource + "x"),
        event(serviceName="other"),
        event(first=False, last=False),
        event(op="../../other"),
        {"data": "!!"},
    ],
)
def test_reject_delivery(message):
    store, api = Memory(), API()
    request(store)
    assert delivery(store, api, message)["phase"] == "BLOCKED"


@pytest.mark.parametrize(
    "bad",
    [
        dict(name="other"),
        dict(targetId="other"),
        dict(targetProject="other"),
        dict(operationType="CLONE"),
        dict(status="RUNNING"),
        dict(error={"errors": [{}]}),
        dict(insertTime=ts(-90)),
        dict(endTime=ts(1)),
    ],
)
def test_api_mismatch(bad):
    store, api = Memory(), API()
    request(store)
    api.operation.update(bad)
    assert delivery(store, api, event())["phase"] == "BLOCKED"


def test_second_page_competing_restore():
    session = Mock()
    op = API().operation
    session.get.return_value.json.side_effect = [
        op,
        dict(items=[op], nextPageToken="2"),
        dict(items=[dict(op, name="other", status="RUNNING")]),
    ]
    store = Memory()
    request(store)
    assert (
        delivery(store, Operations(session, TARGET), event())["category"]
        == "competing_restore"
    )
    assert session.get.call_args.kwargs["params"]["instance"] == TARGET.instance


def test_no_event_content_in_logs_or_control(capsys):
    store, api = Memory(), API()
    request(store)
    state = delivery(store, api, event(status={"message": "private row"}))
    report(state, 0)
    logs = capsys.readouterr().out
    assert "private row" not in logs + repr(store.records)
    assert PRINCIPAL not in logs and BACKUP not in logs
    assert json.loads(logs)["severity"] == "ERROR"


def test_observer_consumes_its_own_subscription(monkeypatch, capsys):
    from scripts.staging_restore import observer

    store, api = Memory(), API()
    refresh = request(store)
    monkeypatch.setenv("CONNECTION", f"{TARGET.project}:some-region:{TARGET.instance}")
    monkeypatch.setenv("CONTROL_BUCKET", "control")
    monkeypatch.setenv("SUBSCRIPTION", "projects/my-project/subscriptions/observer")
    monkeypatch.setattr(observer.storage, "Client", Mock())
    monkeypatch.setattr(
        observer.google.auth, "default", Mock(return_value=(None, None))
    )
    monkeypatch.setattr(observer, "Store", Mock(return_value=store))
    monkeypatch.setattr(observer, "Operations", Mock(return_value=api))
    monkeypatch.setattr(
        observer, "observe", lambda st, t, a, message=None: delivery(st, a, message)
    )
    session = Mock()
    monkeypatch.setattr(observer, "AuthorizedSession", Mock(return_value=session))
    session.post.return_value.json.return_value = {
        "receivedMessages": [
            {"message": event(offset=-70, op="old"), "ackId": "old"},
            {"message": event(first=False), "ackId": "end"},
            {"message": event(last=False), "ackId": "start"},
        ]
    }
    api.get = Mock(side_effect=[TimeoutError, api.operation])
    with pytest.raises(TimeoutError):
        observer.run(0)
    assert store.read("progress/" + refresh)[0]["phase"] == "OBSERVING"
    assert session.post.call_count == 3  # pull, then acknowledge only old and end
    session.post.return_value.json.return_value["receivedMessages"] = [
        {"message": event(last=False), "ackId": "start"}
    ]
    observer.run(0)
    assert session.post.call_args.kwargs["json"] == {"ackIds": ["start"]}
    assert store.read("progress/" + refresh)[0]["phase"] == "OBSERVED"
    logs = capsys.readouterr().out
    assert (
        "prior_window" in logs
        and "OBSERVED" in logs
        and BACKUP not in logs
        and PRINCIPAL not in logs
    )


def test_generation_preconditions():
    bucket = Mock()
    store = control.Store(bucket)
    blob = bucket.get_blob.return_value
    blob.generation = 7
    blob.download_as_bytes.return_value = b'{"phase":"OBSERVED"}'
    assert store.read("progress/test") == ({"phase": "OBSERVED"}, 7)
    assert blob.download_as_bytes.call_args.kwargs["if_generation_match"] == 7
    store.write("active", {"refresh": "test"})
    upload = bucket.blob.return_value.upload_from_string
    assert upload.call_args.kwargs["if_generation_match"] == 0
    store.write("progress/test", {"phase": "BLOCKED"}, 7)
    assert upload.call_args.kwargs["if_generation_match"] == 7


@pytest.mark.parametrize(
    "field,problem",
    [
        ("BACKUP", "latest"),
        ("BACKUP", "projects/other/backups/abc"),
        ("GITHUB_RUN_ATTEMPT", "2"),
        ("GITHUB_REF", "refs/heads/other"),
        ("RECOVERY_CONFIRMED", "false"),
        ("RECOVERY_POINT", BACKUP),
        ("STAGING_REFRESH_INSTANCE", "wrong"),
        ("SERVICE_STATE", "{}"),
        ("SERVICE_STATE", json.dumps(dict(STATE, staff="true"))),
        (None, None),
    ],
)
def test_protected_preflight_and_deploy_guard(monkeypatch, field, problem):
    from scripts.staging_restore import operator

    store = Memory()
    connection = f"{TARGET.project}:europe-west1:{TARGET.instance}"
    store.write("target", dict(mode="observe", connection=connection))
    monkeypatch.setattr(operator.storage, "Client", Mock())
    monkeypatch.setattr(operator, "Store", Mock(return_value=store))
    for key, value in dict(
        GITHUB_REF="refs/heads/main",
        GITHUB_RUN_ATTEMPT="1",
        STAGING_RESTORE_BUCKET="control",
        STAGING_REFRESH_INSTANCE=connection,
        BACKUP=BACKUP,
        RESTORE_PRINCIPAL=PRINCIPAL,
        RECOVERY_POINT="projects/my-project/backups/recovery",
        RECOVERY_CONFIRMED="true",
        SERVICE_STATE=json.dumps(STATE),
    ).items():
        monkeypatch.setenv(key, value)
    operator.main("guard")
    if field:
        monkeypatch.setenv(field, problem)
        with pytest.raises(ValueError):
            operator.main("preflight")
        assert set(store.records) == {"target"}
        return
    operator.main("preflight")
    with pytest.raises(ValueError, match="lock held"):
        operator.main("guard")
    with pytest.raises(ValueError, match="lock held"):
        operator.main("preflight")


def test_missing_event_and_late_start():
    store, api = Memory(), API()
    request(store)
    assert delivery(store, api)["phase"] == "OBSERVING"
    assert delivery(store, api, event(first=False))["phase"] == "OBSERVING"
    assert delivery(store, api, now=NOW + control.WINDOW)["phase"] == "BLOCKED"
    assert (
        delivery(store, api, event(last=False), now=NOW + control.WINDOW)["phase"]
        == "BLOCKED"
    )
