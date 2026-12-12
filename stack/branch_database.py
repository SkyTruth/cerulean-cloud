"""Names shared by the deployment job and the Pulumi runtime."""

import re

BRANCH_ROLE = "cerulean_test_branch"
BRANCH_NAME = re.compile(r"ceru_test_[1-9][0-9]{0,19}_[1-9][0-9]{0,9}")


def check_target(stack, name, password):
    if stack != "test" or not BRANCH_NAME.fullmatch(name):
        raise ValueError("Isolated database names are only valid on TEST")
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", password):
        raise ValueError("Set TEST_BRANCH_PASSWORD to a URL-safe random password")
