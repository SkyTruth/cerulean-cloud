"""Cloud run main for tipg

Run this locally with:
uvicorn --port $PORT --host 0.0.0.0 cerulean_cloud.cloud_run_tipg.handler:app

Make sure to set in your environment:
- tipg_NAME
- tipg_TEMPLATES
- DATABASE_URL

"""

import logging
from contextlib import asynccontextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, List, Optional

import jinja2
import pydantic_settings
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from mangum import Mangum
from pygeofilter import ast
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.templating import Jinja2Templates
from starlette_cramjam.middleware import CompressionMiddleware
from tipg import __version__ as tipg_version
from tipg.collections import register_collection_catalog
from tipg.database import close_db_connection, connect_to_db
from tipg.dependencies import FilterLang, filter_query
from tipg.errors import DEFAULT_STATUS_CODES, add_exception_handlers
from tipg.factory import Endpoints
from tipg.middleware import CacheControlMiddleware
from tipg.settings import APISettings, DatabaseSettings

from cerulean_cloud.cloud_run_tipg.agent_docs import (
    AgentDiscoveryMiddleware,
    DocumentationCatalogMiddleware,
    router as agent_docs_router,
)

settings = APISettings()
db_settings = DatabaseSettings()
# Missing allowlists expose no collections. TiPG otherwise discovers everything.
db_settings.tables = db_settings.tables or []
db_settings.functions = db_settings.functions or []


class PostgresSettings(pydantic_settings.BaseSettings):
    """Postgres-specific API settings.

    Note: We can't use PostgresSettings from TiPG because of the weird GCP DB url
          See https://github.com/developmentseed/tipg/issues/32

    Attributes:
        postgres_user: postgres username.
        postgres_pass: postgres password.
        postgres_host: hostname for the connection.
        postgres_port: database port.
        postgres_dbname: database name.
    """

    postgres_user: Optional[str] = None
    postgres_pass: Optional[str] = None
    postgres_host: Optional[str] = None
    postgres_port: Optional[str] = None
    postgres_dbname: Optional[str] = None

    database_url: Optional[str] = None

    db_min_conn_size: int = 1
    db_max_conn_size: int = 10
    db_max_queries: int = 50000
    db_max_inactive_conn_lifetime: float = 300

    class Config:
        """model config"""

        env_file = ".env"


postgres_settings = PostgresSettings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await _initialize_db(app)

    yield
    # shutdown
    await close_db_connection(app)
    if getattr(app.state, "pool", None):
        await app.state.pool.close()


app = FastAPI(
    title=settings.name,
    version=tipg_version,
    openapi_url="/api",
    docs_url="/api.html",
    description="Read the [API guide](/guide) for query examples, data definitions and interpretation guidance.",
    lifespan=lifespan,
)

templates_location: List[Any] = [
    jinja2.FileSystemLoader(
        "cerulean_cloud/cloud_run_tipg/templates/"
    ),  # custom template directory
    jinja2.PackageLoader("tipg", "templates"),  # default template directory
]

templates = Jinja2Templates(directory="cerulean_cloud/cloud_run_tipg/templates/")
templates.env.loader = jinja2.ChoiceLoader(templates_location)
app.state.guide_templates = templates

_curated_request = ContextVar("curated_request", default=False)


def _normalize_nulls(node):
    """TiPG 1.0.1 ignores IsNull.not_ but honors an explicit NOT node."""
    if isinstance(node, ast.IsNull) and node.not_:
        return ast.Not(ast.IsNull(node.lhs, False))
    if isinstance(node, ast.Combination):
        return type(node)(_normalize_nulls(node.lhs), _normalize_nulls(node.rhs))
    if isinstance(node, ast.Not):
        return ast.Not(_normalize_nulls(node.sub_node))
    return node


def _collection_filter(
    request: Request,
    query: Optional[str] = Query(None, alias="filter"),
    filter_lang: Optional[FilterLang] = Query(None, alias="filter-lang"),
):
    node = filter_query(query, filter_lang)
    if request.path_params.get("collectionId", "").startswith("api."):
        return _normalize_nulls(node)
    return node


app.dependency_overrides[filter_query] = _collection_filter


async def _collection_access(request: Request):
    """Scope the restricted role to v2, including tiles and single items."""
    if not request.path_params.get("collectionId", "").startswith("api."):
        yield
        return
    # TiPG 1.0 skips the spatial predicate entirely when geometry is disabled.
    if (
        "bbox" in request.query_params
        and request.query_params.get("geom-column", "").lower() == "none"
    ):
        raise HTTPException(
            422, "Use bbox-only=true with bbox instead of geom-column=none."
        )
    if "mmsi_or_structure_id" in request.query_params:
        raise HTTPException(
            422,
            "Use source_type=VESSEL or INFRA with source_ext_id on api.source_associations.",
        )
    token = _curated_request.set(True)
    try:
        yield
    finally:
        _curated_request.reset(token)


async def _setup_connection(conn):
    if _curated_request.get():
        # SET ROLE does not apply login defaults. Let the planner start at a
        # specific source instead of computing every slick before the join.
        await conn.execute("""
            SET ROLE cerulean_api_reader;
            SET default_transaction_read_only = on;
            SET statement_timeout = '10s';
            SET from_collapse_limit = 20;
            SET join_collapse_limit = 20;
        """)


async def _reset_connection(conn):
    # PostgreSQL's RESET ALL omits the role. Restore it in the same round trip.
    await conn.execute("RESET ROLE; " + conn.get_reset_query())


# Register endpoints.
endpoints = Endpoints(title=settings.name, templates=templates)
app.include_router(endpoints.router, dependencies=[Depends(_collection_access)])
app.include_router(agent_docs_router)
app.add_middleware(AgentDiscoveryMiddleware)


# Set all CORS enabled origins
if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "HEAD"],
        allow_headers=["*"],
        expose_headers=["Link", "ETag"],
    )

app.add_middleware(CacheControlMiddleware, cachecontrol=settings.cachecontrol)
app.add_middleware(CompressionMiddleware)
app.add_middleware(
    DocumentationCatalogMiddleware,
    func=register_collection_catalog,
    ttl=300,  # 5 minutes, or adjust as needed
    db_settings=db_settings,  # passed as **kwargs
)
add_exception_handlers(app, DEFAULT_STATUS_CODES)


@app.get("/register", include_in_schema=False)
async def register_table(request: Request):
    """Manually register tables"""
    if getattr(request.app.state, "pool", None) is None:
        await _initialize_db(request.app)
    else:
        await register_collection_catalog(request.app, db_settings=db_settings)
    return {
        "status": "ok",
        "registered": list(request.app.state.collection_catalog.keys()),
    }


async def _initialize_db(app: FastAPI):
    """Common DB setup: connect and register catalog."""
    await connect_to_db(
        app,
        settings=postgres_settings,
        schemas=db_settings.schemas,
        setup=_setup_connection,
        reset=_reset_connection,
    )
    await register_collection_catalog(app, db_settings=db_settings)


@app.get("/health", description="Health Check", tags=["Health Check"])
def ping():
    """Health check."""
    return {"ping": "pong!"}


@app.get("/robots.txt", description="Robots.txt", tags=["Robots.txt"])
def get_robots_txt():
    """Return the robots.txt file that controls web crawler access to the API.

    This endpoint serves the robots.txt file which provides instructions to web crawlers
    about which parts of the API they are allowed to access. The file should be placed
    in the root directory of the project.

    Returns:
        FileResponse: The robots.txt file content
    """
    return FileResponse(Path(__file__).resolve().parents[1] / "robots.txt")


logging.getLogger("mangum.lifespan").setLevel(logging.ERROR)
logging.getLogger("mangum.http").setLevel(logging.ERROR)

handler = Mangum(app, lifespan="auto")
