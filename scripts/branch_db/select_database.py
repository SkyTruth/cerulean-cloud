"""Decide routing before credentials, package installs, or either Pulumi update."""

import os
import subprocess


def isolation_required(force=False):
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    # A previously executed revision is never re-run by Alembic. Require an
    # append-only history, including all migrations now on main.
    base = git("rev-parse", "--verify", "refs/remotes/origin/main")
    if git(
        "diff",
        "--no-renames",
        "--diff-filter=a",
        "--name-only",
        base,
        "HEAD",
        "--",
        "alembic/versions",
    ):
        raise ValueError(
            "Sync with main and add a new revision instead of editing migration history"
        )
    return force or bool(
        git("diff", "--name-only", base, "HEAD", "--", "alembic", "alembic.ini")
    )


if __name__ == "__main__":
    isolated = isolation_required(os.environ.get("FORCE_ISOLATION") == "true")
    name = (
        f"ceru_test_{os.environ['GITHUB_RUN_ID']}_{os.environ['GITHUB_RUN_ATTEMPT']}"
        if isolated
        else ""
    )
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        print(f"name={name or 'shared'}", file=out)
    print(f"TEST database: {name or 'shared'}")
