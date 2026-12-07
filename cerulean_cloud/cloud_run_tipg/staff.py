"""Authenticated ASGI entry point for the staff Cloud Run revision."""

import os
from secrets import compare_digest

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import Message, Receive, Scope, Send

from cerulean_cloud.cloud_run_tipg import handler


def create_app():
    """Uvicorn factory. A missing staff key prevents the revision from starting."""
    key = os.environ.get("TIPG_STAFF_KEY", "")
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise ValueError("TIPG_STAFF_KEY must be a nonempty ASCII bearer token")
    expected = key.encode("ascii")
    tipg = handler.app

    async def staff(scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            await tipg(scope, receive, send)
            return

        async def private_response(message: Message):
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["Cache-Control"] = "private, no-store"
            await send(message)

        header = Headers(scope=scope).get("authorization", "")
        scheme, _, supplied = header.partition(" ")
        if scheme.lower() != "bearer" or not compare_digest(
            supplied.encode("latin-1"), expected
        ):
            response = JSONResponse(
                {"detail": "Valid staff bearer key required"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, private_response)
            return
        await tipg(scope, receive, private_response)

    return staff
