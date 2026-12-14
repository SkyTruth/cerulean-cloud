"""Names shared by the deployment job and the Pulumi runtime."""

import os
import re
from subprocess import check_output

BRANCH_ROLE = "cerulean_test_branch"
BRANCH_NAME = re.compile(r"ceru_test_[1-9][0-9]{0,19}_[1-9][0-9]{0,9}")


def check_target(stack, name, password):
    if stack != "test" or not BRANCH_NAME.fullmatch(name):
        raise ValueError("Isolated database names are only valid on TEST")
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", password):
        raise ValueError("Set TEST_BRANCH_PASSWORD to a URL-safe random password")


def isolation_required(force=False):
    base = ["git", "diff", "--name-only", "--no-renames", "origin/main", "HEAD"]
    if check_output([*base, "--diff-filter=a", "--", "alembic/versions"]):
        raise ValueError("Sync with main and add a new revision")
    return force or bool(check_output([*base, "--", "alembic", "alembic.ini"]))


if __name__ == "__main__":
    env = os.environ
    name = ""
    if isolation_required(env["FORCE_ISOLATION"] == "true"):
        if env["CONFIGURED"] != "true":
            raise SystemExit("Configure isolated TEST before deploying migrations")
        name = f"ceru_test_{env['GITHUB_RUN_ID']}_{env['GITHUB_RUN_ATTEMPT']}"
    with open(env["GITHUB_ENV"], "a") as out:
        print(f"TEST_BRANCH_DATABASE={name}", file=out)
