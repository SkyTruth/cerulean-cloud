"""Shared TEST names and guards for the deployment job and Pulumi runtime."""

import re

BRANCH_ROLE = "cerulean_test_branch"
LIVE = "cerulean-cloud-test-database"
NEXT = LIVE + "-next"
BACKUP = LIVE + "-last-deploy"
ROUTE = re.compile(r"[1-9][0-9]{0,19}_[1-9][0-9]{0,9}")
BRANCH_NAME = re.compile("ceru_test_" + ROUTE.pattern)


def check_target(stack, name, password):
    if stack != "test" or name != NEXT:
        raise ValueError("Only the TEST candidate can be restored or migrated")
    check_password(password)


def check_password(password):
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", password):
        raise ValueError("Set TEST_BRANCH_PASSWORD to a URL-safe random password")
