import json
from io import BytesIO
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from scripts import schema_sync as sync


@pytest.fixture
def deployment(monkeypatch, tmp_path):
    branch = "feature/example"
    manifest = {
        "environment": "test",
        "branch": branch,
        "commit": "deployed",
        "inputs_sha256": "matching",
        "revision": "abc",
    }
    archive = BytesIO()
    with ZipFile(archive, "w") as bundle:
        bundle.writestr("manifest.json", json.dumps(manifest))
        bundle.writestr("database_schema.py", "class Slick: pass")
        bundle.writestr("database_schema.sql", "-- PostgreSQL database dump complete")

    run = {"id": 123, "head_sha": "deployed", "run_attempt": 2}
    artifact = {"id": 7, "name": "database-schema-test-2", "expired": False}
    fetch = Mock(
        side_effect=[
            json.dumps({"workflow_runs": [run]}),
            json.dumps({"artifacts": [artifact]}),
            archive.getvalue(),
        ]
    )
    monkeypatch.setattr(sync, "fetch", fetch)
    monkeypatch.setattr(sync, "credentials", lambda: ["token"])
    monkeypatch.setattr(sync, "input_digest", lambda: "matching")
    monkeypatch.setattr(sync, "OUTPUT", tmp_path)
    monkeypatch.setattr(
        sync, "git", lambda cmd, *args: branch if cmd == "branch" else ""
    )
    return fetch


def test_sync_matching_deployment(deployment, tmp_path):
    sync.main()
    assert "branch=feature%2Fexample" in deployment.call_args_list[0].args[0]
    assert deployment.call_args.args[0] == "artifacts/7/zip"
    assert {path.name for path in tmp_path.iterdir()} == set(sync.FILES)


def test_sync_rejects_stale_migrations(deployment, tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "input_digest", lambda: "newer")
    with pytest.raises(ValueError, match="schema inputs"):
        sync.main()
    assert not list(tmp_path.iterdir())


def test_sync_preserves_local_edits(tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "OUTPUT", tmp_path)
    monkeypatch.setattr(sync, "git", lambda *args: " M database_schema.py")
    orm = tmp_path / "database_schema.py"
    orm.write_text("work in progress")
    with pytest.raises(ValueError, match="Local schema"):
        sync.install({name: b"generated" for name in sync.FILES})
    assert orm.read_text() == "work in progress"
    assert not (tmp_path / "database_schema.sql").exists()
