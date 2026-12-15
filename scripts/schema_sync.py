"""Run python scripts/schema_sync.py after a successful TEST deployment."""

import json
import os
import shutil
import subprocess
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

if __package__:
    from .schema_assets import FILES, INPUTS, ROOT, git, input_digest
else:
    from schema_assets import FILES, INPUTS, ROOT, git, input_digest

REPO = "SkyTruth/cerulean-cloud"
OUTPUT = ROOT / "cerulean_cloud"


def credentials():
    """Only ask Git for this repository's HTTPS credential, without prompting."""
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")
    result = subprocess.run(
        ["git", "credential", "fill"],
        cwd=ROOT,
        input=f"url=https://github.com/{REPO}.git\n\n",
        capture_output=True,
        text=True,
        env=env,
    )
    for line in result.stdout.splitlines():
        if line.startswith("password="):
            yield line.removeprefix("password=")
    if shutil.which("gh"):
        result = subprocess.run(
            ["gh", "auth", "token", "--hostname", "github.com"],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            yield result.stdout.strip()


def fetch(path, token):
    request = Request(f"https://api.github.com/repos/{REPO}/actions/{path}")
    # GitHub redirects ZIP downloads to signed URLs on another host.
    request.add_unredirected_header("Authorization", f"Bearer {token}")
    with urlopen(request, timeout=30) as response:
        return response.read()


def download(branch, token):
    query = urlencode(
        dict(branch=branch, event="workflow_dispatch", status="success", per_page=1)
    )
    runs = json.loads(fetch(f"workflows/test_and_deploy.yml/runs?{query}", token))[
        "workflow_runs"
    ]
    if not runs:
        raise ValueError(
            f"No successful TEST run for {branch}. Deploy this branch first."
        )
    run = runs[0]
    name = f"database-schema-test-{run['run_attempt']}"
    items = json.loads(fetch(f"runs/{run['id']}/artifacts?name={name}", token))[
        "artifacts"
    ]
    artifact = next((a for a in items if a["name"] == name and not a["expired"]), None)
    if not artifact:
        raise ValueError("No current schema artifact on the latest run. Redeploy TEST.")
    archive = fetch(f"artifacts/{artifact['id']}/zip", token)
    with ZipFile(BytesIO(archive)) as bundle:
        manifest = json.loads(bundle.read("manifest.json"))
        if (
            manifest["environment"] != "test"
            or manifest["branch"] != branch
            or manifest["commit"] != run["head_sha"]
            or manifest["inputs_sha256"] != input_digest()
        ):
            raise ValueError(
                "TEST artifact does not match this branch's schema inputs. Redeploy TEST."
            )
        files = {name: bundle.read(name) for name in FILES}
    if b"-- PostgreSQL database dump complete" not in files["database_schema.sql"]:
        raise ValueError("Incomplete SQL dump")
    orm = files["database_schema.py"]
    if not orm.strip():
        raise ValueError("Empty ORM")
    compile(orm, "database_schema.py", "exec")
    print(f"TEST run {run['id']} · {branch} · Alembic {manifest['revision']}")
    return files


def install(files):
    # Prepare both files on the same filesystem before touching the checkout.
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        folder = Path(tmp)
        for name in FILES:
            (folder / name).write_bytes(files[name])
        paths = [OUTPUT / name for name in FILES]
        if git("status", "--porcelain", "--untracked-files=all", "--", *INPUTS, *paths):
            raise ValueError(
                "Local schema inputs or outputs have changes. Save them before syncing."
            )
        changed = []
        try:
            for path in paths:
                if path.exists():
                    shutil.copy2(path, folder / (path.name + ".old"))
                (folder / path.name).replace(path)
                changed.append(path)
        except OSError:
            for path in changed:
                backup = folder / (path.name + ".old")
                if backup.exists():
                    backup.replace(path)
                else:
                    path.unlink()
            raise


def main():
    branch = git("branch", "--show-current")
    if not branch:
        raise ValueError("Check out the deployed branch before syncing.")
    original_head = git("rev-parse", "HEAD")
    for token in credentials():
        try:
            files = download(branch, token)
        except HTTPError as exc:
            if exc.code in (401, 403, 404):
                continue
            raise
        if (
            git("branch", "--show-current") != branch
            or git("rev-parse", "HEAD") != original_head
        ):
            raise ValueError("Branch changed during download. Run sync again.")
        install(files)
        print(
            git("status", "--short", "--", *(OUTPUT / name for name in FILES))
            or "Already up to date."
        )
        return
    raise ValueError(
        "Need GitHub Actions read access. Configure your Git HTTPS credential or run gh auth login."
    )


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        OSError,
        KeyError,
        BadZipFile,
        SyntaxError,
        subprocess.CalledProcessError,
    ) as error:
        raise SystemExit(f"Schema sync failed: {error}")
