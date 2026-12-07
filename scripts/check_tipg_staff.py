"""Smoke-test the deployed staff catalog. Read its bearer token from stdin."""

import os
import sys

import httpx

from stack.tipg_staff_access import STAFF_TABLES


def main():
    key = sys.stdin.read()
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise ValueError("Invalid staff bearer secret format")
    with httpx.Client(base_url=os.environ["TIPG_STAFF_URL"], timeout=30) as client:
        path = "/collections?f=json&limit=100"
        if client.get(path).status_code != 401:
            raise RuntimeError("Staff catalog did not reject anonymous access")
        client.headers["Authorization"] = f"Bearer {key}"
        # A revision can have started before the post-migration grants changed.
        client.get("/register").raise_for_status()
        response = client.get(path)
        response.raise_for_status()
        actual = {item["id"] for item in response.json()["collections"]}
        expected = {f"public.{name}" for name in STAFF_TABLES}
        if actual != expected:
            raise RuntimeError(f"Unexpected staff catalog: {actual ^ expected}")


if __name__ == "__main__":
    main()
