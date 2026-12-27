"""Cloud run main for tipg

Run this locally with:
uvicorn --port $PORT --host 0.0.0.0 cerulean_cloud.cloud_run_tipg.handler:app

Make sure to set in your environment:
- tipg_NAME
- tipg_TEMPLATES
- DATABASE_URL

"""

import asyncio
import json
import logging
import math
import re
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from decimal import Decimal
from itertools import chain, pairwise
from pathlib import Path
from typing import Any, List, Literal, Optional

import asyncpg
import jinja2
import pydantic_settings
from buildpg import Func, RawDangerous, SqlBlock, V, clauses, funcs
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from geojson_pydantic import MultiPolygon, Polygon
from mangum import Mangum
from pydantic import BaseModel, Field, field_validator
from pygeofilter import ast
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.templating import Jinja2Templates
from starlette_cramjam.middleware import CompressionMiddleware
from tipg import __version__ as tipg_version
from tipg.collections import (
    PgCollection,
    features_settings,
    register_collection_catalog,
)
from tipg.database import close_db_connection, connect_to_db
from tipg.dependencies import (
    CollectionParams,
    FilterLang,
    ItemsOutputType,
    bbox_query,
    datetime_query,
    filter_query,
)
from tipg.errors import (
    DEFAULT_STATUS_CODES,
    InvalidDatetime,
    InvalidGeometryColumnName,
    InvalidPropertyName,
    TiPgError,
    add_exception_handlers,
)
from tipg.factory import Endpoints
from tipg.middleware import CacheControlMiddleware
from tipg.resources.enums import MediaType
from tipg.resources.response import GeoJSONResponse
from tipg.settings import APISettings, DatabaseSettings

from cerulean_cloud.cloud_run_tipg.agent_docs import (
    AgentDiscoveryMiddleware,
    DocumentationCatalogMiddleware,
    router as agent_docs_router,
)

from cerulean_cloud.db_route import check_test_route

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


def _display_value(value, key):
    """Shorten UTC timestamps and round measurements only in HTML."""
    if value is None:
        return "—"
    if isinstance(value, str):
        return re.sub(
            r"^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})(?:\.\d+)?(?:Z|\+00:00)$",
            r"\1 \2 UTC",
            value,
        )
    if not isinstance(value, (float, Decimal)):
        return value
    digits = 4 if key in {"area_m2", "perimeter_m", "length_m"} else 3
    return format(Decimal(format(float(value), f"#.{digits}g")), "f")


templates = Jinja2Templates(directory="cerulean_cloud/cloud_run_tipg/templates/")
templates.env.loader = jinja2.ChoiceLoader(templates_location)
templates.env.filters["display_value"] = _display_value
app.state.guide_templates = templates

_curated_request = ContextVar("curated_request", default=False)


def _normalize_filter(node):
    """Rewrite the CQL2 nodes that TiPG 1.0.1 renders incorrectly."""
    if isinstance(node, list):
        return [_normalize_filter(child) for child in node]
    # Bind time literals as instants. A bare parameter takes the column's type,
    # and asyncpg rejects UTC offsets for columns without a time zone. The
    # session runs in UTC, so naive columns and dates compare correctly.
    if isinstance(node, datetime):
        instant = node if node.tzinfo else node.replace(tzinfo=timezone.utc)
        return ast.Function("to_timestamp", [instant.timestamp()])
    if not isinstance(node, ast.Node):
        return node
    for name, child in vars(node).items():
        setattr(node, name, _normalize_filter(child))
    # The text parser reads DATE('2025-05-01') as a function call.
    if isinstance(node, ast.Function) and node.name == "date":
        if isinstance(node.arguments[0], str):
            return _normalize_filter(datetime.strptime(node.arguments[0], "%Y-%m-%d"))
    # TiPG ignores IsNull.not_ but honors an explicit NOT node.
    if isinstance(node, ast.IsNull) and node.not_:
        return ast.Not(ast.IsNull(node.lhs, False))
    # TiPG applies both bounds to one expression: "id >= 1 <= 2".
    if isinstance(node, ast.Between):
        both = ast.And(
            ast.GreaterEqual(node.lhs, node.low), ast.LessEqual(node.lhs, node.high)
        )
        return ast.Not(both) if node.not_ else both
    # TiPG binds the options as one array, which cannot hold expressions.
    if isinstance(node, ast.In) and any(
        isinstance(option, ast.Node) for option in node.sub_nodes
    ):
        either = ast.Or.from_items(
            *(ast.Equal(node.lhs, option) for option in node.sub_nodes)
        )
        return ast.Not(either) if node.not_ else either
    return node


def _collection_filter(
    request: Request,
    query: Optional[str] = Query(None, alias="filter"),
    filter_lang: Optional[FilterLang] = Query(None, alias="filter-lang"),
):
    if not request.path_params.get("collectionId", "").startswith("api."):
        return filter_query(query, filter_lang)
    if filter_lang and not query:
        raise HTTPException(422, "Use filter-lang with a filter expression.")
    try:
        # The text and JSON parsers raise different syntax and grammar errors.
        return _normalize_filter(filter_query(query, filter_lang))
    except Exception as exc:
        raise HTTPException(
            422, "Check the CQL2 filter syntax and filter-lang."
        ) from exc


def _collection_bbox(request: Request, bbox: Optional[str] = Query(None)):
    if not request.path_params.get("collectionId", "").startswith("api."):
        return bbox_query(bbox)
    if bbox is None:
        return None
    try:
        bounds = bbox_query(bbox)
    except ValueError as exc:
        raise HTTPException(422, "Use numeric bbox coordinates.") from exc
    if not bounds or len(bounds) != 4 or not all(map(math.isfinite, bounds)):
        raise HTTPException(422, "Use bbox=west,south,east,north in WGS84 degrees.")
    if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
        raise HTTPException(
            422,
            "Order bbox west to east and south to north. Split date-line crossings.",
        )
    return bounds


app.dependency_overrides[filter_query] = _collection_filter
app.dependency_overrides[bbox_query] = _collection_bbox

# TiPG ignores unknown query keys. Only accept item controls, collection
# properties and attribution so a requested filter cannot silently disappear.
_AREA_FILTERS = {
    "q": ("api.area_catalog",),
    "area_type": ("api.area_catalog", "api.area_associations"),
    "area_id": ("api.curated_slicks", "api.area_associations"),
}
_SOURCE_FILTERS = {"source_type", "source_ext_id"}
# NULLS LAST would bypass the indexes on these columns.
_NEVER_NULL = frozenset(
    "id slick_id area_id area_m2 length_m perimeter_m polsby_popper fill_factor".split()
)
_TILE_CONTROLS = frozenset(
    "ids datetime bbox properties filter filter-lang geom-column datetime-column "
    "limit sortby".split()
)
_ITEM_CONTROLS = _TILE_CONTROLS.union(
    "f offset bbox-only simplify count cursor".split(), _AREA_FILTERS
)


def _check_datetime_interval(value: str | None):
    if value and value.count("/") > 1:
        raise HTTPException(
            422, "Use one timestamp or a single datetime=start/end interval."
        )


async def _collection_access(request: Request):
    """Apply v2 connection settings to collections, tiles and single items."""
    collection = request.path_params.get("collectionId", "")
    if not collection.startswith("api."):
        yield
        return
    params = request.query_params
    if request.scope["route"].name != "items":
        if params.keys() & _AREA_FILTERS.keys():
            raise HTTPException(422, "Use area filters on an /items search.")
        if collection == "api.curated_slicks" and params.keys() & _SOURCE_FILTERS:
            raise HTTPException(422, "Use source filters on an /items search.")
    if "datetime-column" in params and not params.get("datetime"):
        raise HTTPException(422, "Use datetime-column with datetime=start/end.")
    _check_datetime_interval(params.get("datetime"))
    # TiPG 1.0 skips the spatial predicate entirely when geometry is disabled.
    if "bbox" in params and params.get("geom-column", "").lower() == "none":
        raise HTTPException(
            422, "Use bbox-only=true with bbox instead of geom-column=none."
        )
    token = _curated_request.set(True)
    try:
        yield
    except asyncpg.QueryCanceledError as exc:
        if "statement timeout" not in str(exc):
            raise
        raise HTTPException(
            504,
            "Query timed out. Narrow datetime, bbox or area_id, or omit count=exact.",
        ) from exc
    except asyncpg.DataError as exc:
        raise HTTPException(
            422, "Check the IDs and filter values against the collection's queryables."
        ) from exc
    except (
        asyncpg.SyntaxOrAccessError,
        asyncpg.FeatureNotSupportedError,
        asyncpg.ReadOnlySQLTransactionError,
        asyncpg.InternalServerError,  # PostGIS reports bad geometry arguments here.
    ) as exc:
        if "filter" not in params:
            raise
        raise HTTPException(
            422, "Use compatible field types and operators in filter."
        ) from exc
    finally:
        _curated_request.reset(token)


async def _setup_connection(conn):
    await check_test_route(conn)
    if _curated_request.get():
        # Let the planner start at a specific source instead of computing
        # every slick before the join.
        await conn.execute("""
            SET default_transaction_read_only = on;
            SET TIME ZONE 'UTC';
            SET statement_timeout = '10s';
            SET from_collapse_limit = 20;
            SET join_collapse_limit = 20;
            SET plan_cache_mode = force_custom_plan;
        """)


class _SharedPool:
    """Limit v2 to half the connections, so v1 always has some left."""

    # Half the statement timeout. A burst of ordinary queries clears within it.
    # A longer wait means slow queries hold every slot.
    wait = 5

    def __init__(self, pool, size: int):
        self._pool = pool
        self._v2_slots = asyncio.Semaphore(max(1, size // 2))

    def __getattr__(self, name):
        return getattr(self._pool, name)

    def acquire(self, **kwargs):
        if _curated_request.get():
            return self._acquire_v2()
        return self._pool.acquire(**kwargs)

    @asynccontextmanager
    async def _acquire_v2(self):
        # Hold a slot only with its connection. Requests take connections one
        # after another, so none waits for a slot while holding one.
        async with AsyncExitStack() as held:
            try:
                async with asyncio.timeout(self.wait):
                    await held.enter_async_context(self._v2_slots)
                    conn = await held.enter_async_context(self._pool.acquire())
            except TimeoutError as exc:
                raise HTTPException(
                    503,
                    "The API is busy. Retry in a few seconds.",
                    headers={"Retry-After": "5"},
                ) from exc
            yield conn


class _PagedCollection(PgCollection):
    """Use TiPG's feature query without its unconditional full count."""

    _id_window: Optional[tuple[int, int]] = None
    _class_filters: dict[str, list[str]] = {}
    _area_filter: Optional[SqlBlock] = None
    _source_filter: Optional[SqlBlock] = None
    _csv: bool = False

    def _sortby(self, sortby):
        """Break ties by ID, so pages neither drop nor repeat rows."""
        keys = [key.strip() for key in (sortby or "id").split(",")]
        names = [key[1:].strip() if key[:1] in "+-" else key for key in keys]
        # A slick and area pair is already unique.
        if "id" not in names and not {"slick_id", "area_id"}.issubset(names):
            # Keep the last direction, so one index on (slick_timestamp, id)
            # serves both oldest first and newest first.
            keys.append("-id" if keys[-1].startswith("-") else "id")
            names.append("id")
        order = []
        for key, name in zip(keys, names):
            column = self.get_column(name)
            if not column:
                raise InvalidPropertyName(f"Property {name} does not exist.")
            term = V(name)
            if key.startswith("-"):
                term = term.desc()
                if column.json_type == "number" and name not in _NEVER_NULL:
                    term = term.nulls_last()
            order.append(term)
        return clauses.OrderBy(*order)

    async def _features_query(self, *args, **kwargs):
        # Cerulean stores naive timestamps in UTC. Keep indexed columns intact
        # for filtering and add the offset only when returning v2 features.
        naive = [col.name for col in self.datetime_columns if col.type == "timestamp"]
        async for row in super()._features_query(*args, **kwargs):
            props = row["properties"]
            for name in naive:
                if isinstance(value := props.get(name), datetime):
                    props[name] = value.replace(tzinfo=timezone.utc)
            if self._csv:
                for name, value in props.items():
                    if isinstance(value, (dict, list)):
                        props[name] = json.dumps(value, ensure_ascii=False)
            yield row

    def _datetime_filter_to_sql(self, interval, dt_name):
        try:
            time_filter = super()._datetime_filter_to_sql
            exact = time_filter(interval, dt_name)
            if (
                self.id != "api.scene_inventory"
                or dt_name != "updated_at"
                or interval[0] in ("", "..")
            ):
                return exact
            # A refresh can touch old imagery. Find candidate scenes using the
            # run and detection clocks before computing each scene's counts.
            # Keep the exact test on the latest attempt to discard stale hits.
            candidates = clauses.Clauses(
                clauses.Select(["sentinel1_grd"]),
                clauses.From("public.orchestrator_run"),
                clauses.Where(
                    time_filter(interval, "inference_start_time")
                    | time_filter(interval, "inference_end_time")
                ),
                RawDangerous("UNION ALL"),
                clauses.Select(["sentinel1_grd"]),
                clauses.From("api_private.detection_version"),
                clauses.Join(
                    "public.slick", V("slick.id") == V("detection_version.slick_id")
                ),
                clauses.Join(
                    "public.orchestrator_run",
                    V("orchestrator_run.id") == V("slick.orchestrator_run"),
                ),
                clauses.Where(time_filter(interval, "updated_at")),
            )
            return exact & (V("id") == Func("ANY", Func("ARRAY", candidates)))
        except InvalidDatetime as exc:
            raise HTTPException(
                422, "Specify at least one date and put the start before the end."
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                422, "Use RFC 3339 timestamps with Z or a UTC offset."
            ) from exc

    def _where(self, **filters):
        equalities, instants = [], []
        for key, value in filters.get("properties") or []:
            if key in self._class_filters:
                continue  # Added below with subclasses. CQL2 stays exact.
            if self.get_column(key).is_datetime:
                instants.append((key, value))
                continue
            if key == "source_type":
                value = value.strip().upper()
            equalities.append((key, value))
        filters["properties"] = equalities
        try:
            where = super()._where(**filters)
        except (HTTPException, TiPgError):
            raise
        except Exception as exc:
            if filters.get("cql") is None:
                raise
            raise HTTPException(
                422, "Check the field names and types in filter."
            ) from exc
        for key, value in instants:
            # Casting to the type of a naive column would drop the UTC offset.
            where.logic &= V(key) == funcs.cast(
                funcs.cast(value, "text"), "timestamptz"
            )
        for key, codes in self._class_filters.items():
            field = "id" if self.id == "api.classification_catalog" else key
            where.logic &= V(field) == Func("ANY", codes)
        if self._area_filter is not None:
            where.logic &= self._area_filter
        if self._source_filter is not None:
            where.logic &= self._source_filter
        if not self._id_window:
            return where
        # Apply every filter to the ID selection. Only enrich the requested page.
        limit, offset = self._id_window
        ids = clauses.Clauses(
            clauses.Select(["id"]),
            self._from(None),
            where,
            self._sortby("id"),
            clauses.Limit(limit),
            clauses.Offset(offset),
        )
        return clauses.Where(V("id") == Func("ANY", Func("ARRAY", ids)))

    async def _prepare_classes(self, request: Request):
        params = request.query_params
        groups = {
            key: {code.strip().upper() for code in params[key].split(",")}
            for key in ("classification", "slick_classification")
            if key in params
        }
        if not groups:
            return
        async with request.app.state.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT root.short_name, member.short_name
                FROM public.cls root
                CROSS JOIN LATERAL public.get_slick_subclses(root.id) member
                WHERE root.short_name = ANY($1) AND member.short_name IS NOT NULL
                """,
                list(set.union(*groups.values())),
            )
        for key, roots in groups.items():
            if not roots.issubset(root for root, _ in rows):
                raise HTTPException(
                    422, f"Use {key} codes from api.classification_catalog."
                )
            self._class_filters[key] = sorted(
                {code for root, code in rows if root in roots}
            )

    async def _prepare_filters(self, request: Request):
        params = request.query_params
        curated = self.id == "api.curated_slicks"
        controls = _ITEM_CONTROLS | _SOURCE_FILTERS if curated else _ITEM_CONTROLS
        if request.scope["route"].name == "collection_get_tile":
            controls = _TILE_CONTROLS
        for key in params:
            if key == "tag" or key.startswith("utm_"):
                continue
            if key == "area_ids":
                raise HTTPException(422, "Use area_id to filter by one or more areas.")
            if key in ("mmsi_or_structure_id", "source_ids"):
                raise HTTPException(
                    422,
                    "Use source_type with source_ext_id on api.curated_slicks or api.source_associations.",
                )
            column = self.get_column(key)
            if key == "classification" and self.id == "api.classification_catalog":
                column = self.id_column
            if key not in controls and column is None:
                raise HTTPException(422, f"Unknown parameter {key} for {self.id}.")
            if column and column.json_type == "array":
                raise HTTPException(
                    422, f"Read {key} with properties. Array equality is unsupported."
                )
            if len(params.getlist(key)) != 1:
                raise HTTPException(422, f"Use {key} only once.")
            # TiPG explicitly supports properties= to request geometry alone.
            if key != "properties" and not params[key].strip():
                raise HTTPException(422, f"Provide a value for {key} or remove it.")
            if key in _AREA_FILTERS:
                collections = _AREA_FILTERS[key]
                if self.id not in collections:
                    raise HTTPException(
                        422, f"Use one {key} value on {' or '.join(collections)}."
                    )

        await self._prepare_classes(request)
        if self.id == "api.area_catalog" and "identifiers" in params:
            raise HTTPException(422, "Use q to search for a provider ID.")
        if "geometry" in params:
            raise HTTPException(
                422, "Use bbox or a spatial CQL2 filter to search by location."
            )
        if "bbox" in params and not self.get_geometry_column(params.get("geom-column")):
            raise HTTPException(
                422,
                "Use bbox with a geometry column on a spatial collection, such as api.curated_slicks.",
            )
        if "datetime" in params and not self.datetime_columns:
            raise HTTPException(422, f"{self.id} has no datetime column.")
        source_type = params.get("source_type", "").strip().upper()
        if curated and source_type == "DARK" and "source_ext_id" not in params:
            raise HTTPException(
                422,
                "Use source_type=DARK on api.source_associations. DARK IDs encode estimated length and can repeat.",
            )
        if curated and len(params.keys() & _SOURCE_FILTERS) == 1:
            raise HTTPException(422, "Use source_type and source_ext_id together.")
        if source_type:
            async with request.app.state.pool.acquire() as conn:
                if not await conn.fetchval(
                    "SELECT 1 FROM api.source_type_catalog WHERE id = $1", source_type
                ):
                    raise HTTPException(
                        422, "Choose one code from api.source_type_catalog."
                    )
        if curated and source_type:
            # Match one public pair without multiplying slicks or narrowing source_ids.
            candidates = clauses.Clauses(
                clauses.Select(["slick_id"]),
                clauses.From("api_private.candidates"),
                clauses.Where(
                    (V("source_type") == source_type)
                    & (V("source_ext_id") == params["source_ext_id"])
                ),
            )
            self._source_filter = V("id") == Func("ANY", candidates)
        if "area_type" in params:
            async with request.app.state.pool.acquire() as conn:
                if not await conn.fetchval(
                    "SELECT 1 FROM api.area_type_catalog WHERE id = $1",
                    params["area_type"],
                ):
                    raise HTTPException(
                        422, "Choose one code from api.area_type_catalog."
                    )
        if "q" in params:
            term = params["q"].strip()
            values = Func("jsonb_path_query_array", V("identifiers"), "$.*")
            self._area_filter = Func("jsonb_exists", values, term)
            if not term.isdecimal():
                name = Func("strpos", Func("lower", V("name")), Func("lower", term)) > 0
                extra = clauses.Clauses(
                    clauses.Select(["id"]),
                    clauses.From("api_private.area_search_terms"),
                    clauses.Where(name),
                )
                self._area_filter |= name | (V("id") == Func("ANY", extra))
        if "area_id" in params:
            parts = params["area_id"].split(",")
            if self.id == "api.area_associations" and len(parts) != 1:
                raise HTTPException(422, "Use one area ID on api.area_associations.")
            # The published catalog defines valid IDs. Preserve case and leading zeros.
            ids = sorted(set(parts))
            async with request.app.state.pool.acquire() as conn:
                missing = await conn.fetchval(
                    "SELECT id FROM unnest($1::text[]) requested(id) "
                    "WHERE NOT EXISTS (SELECT FROM api.area_catalog a WHERE a.id = requested.id) LIMIT 1",
                    ids,
                )
            if missing is not None:
                raise HTTPException(
                    422,
                    f"Area {json.dumps(missing[:80])} unavailable. "
                    "Check api.area_type_catalog for published types and copy IDs from api.area_catalog.",
                )
            if curated:
                matches = clauses.Clauses(
                    # Sort distinct IDs before the expensive curation joins.
                    clauses.Select(Func("DISTINCT", V("slick_id"))),
                    clauses.From("api_private.area_matches"),
                    clauses.Where(V("area_id") == Func("ANY", ids)),
                    clauses.OrderBy("slick_id"),
                )
                self._area_filter = V("id") == Func("ANY", matches)

    async def features(self, request: Request, *, limit=None, offset=None, **kwargs):
        params = request.query_params
        # A polygon search returns GeoJSON whatever its Accept header says.
        self._csv = (
            request.scope["route"].name != "search"
            and ItemsOutputType(request, params.get("f")) == MediaType.csv
        )
        if "itemId" in request.path_params:
            # Only the first colon separates the slick from the catalog ID.
            if self.id == "api.area_associations":
                slick, _, area = request.path_params["itemId"].partition(":")
                if (
                    not area
                    or not re.fullmatch("[0-9]{1,19}", slick)
                    or int(slick) >= 2**63
                ):
                    raise HTTPException(404, "Unknown area association.")
                return await super().features(
                    request,
                    properties_filter=[("slick_id", slick), ("area_id", area)],
                    **kwargs,
                )
            return await super().features(request, **kwargs)
        if self.id == "api.area_associations" and not kwargs["sortby"]:
            kwargs["sortby"] = "slick_id,area_id"
        await self._prepare_filters(request)
        tolerance = kwargs["simplify"]
        if tolerance is not None and (not math.isfinite(tolerance) or tolerance < 0):
            raise HTTPException(
                422, "Use a nonnegative, finite simplify tolerance in degrees."
            )
        if (fields := kwargs["properties"]) and fields != [""]:
            for field in fields:
                if not self.get_column(field):
                    raise HTTPException(422, f"Unknown property {field} for {self.id}.")
        count = params.get("count", "none")
        if not 1 <= limit <= features_settings.max_features_per_query:
            raise HTTPException(422, "Use a positive page size within the limit.")
        if count not in ("none", "exact"):
            raise HTTPException(422, "Use count=none or count=exact.")
        if count == "exact":
            if "cursor" in params:
                raise HTTPException(422, "Remove cursor to count the entire selection.")
            page = await super().features(request, limit=limit, offset=offset, **kwargs)
            if page["next"]:
                request.state.next_page = request.url.include_query_params(
                    offset=page["next"]
                )
        else:
            page = await self._page(request, limit, offset, kwargs)
        # TiPG 1.0 reads the first CSV row after sending headers. Stop before
        # streaming when there is no row to supply column names.
        if self._csv and not page["items"]:
            raise HTTPException(204)
        return page

    async def get_tile(self, request: Request, **kwargs):
        await self._prepare_filters(request)
        # TiPG 1.0 writes invalid SQL for a tile without attributes.
        if not self.columns(kwargs["properties"]):
            raise HTTPException(422, "Request at least one property in a tile.")
        return await super().get_tile(request, **kwargs)

    async def _page(self, request, limit, offset, kwargs):
        params = request.query_params
        geom = kwargs["geom"]
        if geom and geom.lower() != "none" and not self.get_geometry_column(geom):
            raise InvalidGeometryColumnName(f"Invalid Geometry Column: {geom}.")
        key = self.id_column
        bits = (
            {"smallint": 16, "integer": 32, "bigint": 64}.get(key.type) if key else None
        )
        use_cursor = bits and (kwargs["sortby"] or "id").strip() in ("id", "+id")
        if "cursor" in params:
            if not use_cursor:
                raise HTTPException(422, "Cursor requires ascending numeric ID order.")
            value = params["cursor"]
            if (
                not re.fullmatch("[0-9]{1,19}", value)
                or int(value).bit_length() >= bits
            ):
                raise HTTPException(422, "Use the numeric cursor from the next link.")
            after = ast.GreaterThan(ast.Attribute(key.name), int(value))
            predicate = kwargs["cql_filter"]
            kwargs["cql_filter"] = (
                ast.And(predicate, after) if predicate is not None else after
            )

        offset = offset or 0
        full_page = self.id == "api.curated_slicks" and kwargs["properties"] is None
        if full_page and use_cursor and offset >= limit:
            self._id_window = (limit + 1, offset)
        skip = 0 if self._id_window else offset
        async with request.app.state.pool.acquire() as conn:
            stream = self._features_query(conn, limit=limit + 1, offset=skip, **kwargs)
            rows = [row async for row in stream]
        # TiPG's GeoJSON links use offsets relative to the current filter (including
        # any cursor). The HTTP Link advances the cursor directly, even for CSV.
        next_offset = None
        if len(rows) > limit:
            rows.pop()
            next_offset = offset + limit
            url = request.url.remove_query_params("offset")
            token = (
                {"cursor": rows[-1]["id"]} if use_cursor else {"offset": next_offset}
            )
            request.state.next_page = url.include_query_params(**token)
        prev = max(offset - limit, 0) if offset else None
        return dict(items=rows, matched=None, next=next_offset, prev=prev)


async def _collection(request: Request, collection=Depends(CollectionParams)):
    if collection.dbschema == "api" and request.scope["route"].name in (
        "item",
        "items",
        "search",
        "collection_get_tile",
    ):
        # Keep page state off the shared catalog entry.
        return _PagedCollection.model_construct(**vars(collection))
    return collection


_MAX_POSITIONS = 50_000
_POSITION_LIMIT_DETAIL = f"Use at most {_MAX_POSITIONS:,} positions across all rings."


def _limit_search_body(app):
    """Bound POST input before FastAPI parses JSON, including chunked uploads."""

    async def limited(scope, receive, send):
        if scope.get("method") != "POST":
            return await app(scope, receive, send)
        remaining = 5_000_000
        # Bound JSON parsing even for densely packed points. At most one ring
        # and polygon per four positions, plus the coordinates and bbox arrays.
        arrays_left = _MAX_POSITIONS + 2 * (_MAX_POSITIONS // 4) + 2

        async def read():
            nonlocal remaining, arrays_left
            message = await receive()
            chunk = message.get("body", b"")
            remaining -= len(chunk)
            if remaining < 0:
                raise HTTPException(413, "Keep the search body within 5 MB.")
            arrays_left -= chunk.count(b"[")
            if arrays_left < 0:
                raise HTTPException(413, _POSITION_LIMIT_DETAIL)
            return message

        await app(scope, read, send)

    return limited


class PolygonSearch(BaseModel, extra="forbid"):
    intersects: Polygon | MultiPolygon = Field(discriminator="type")
    datetime: str | None = Field(None, min_length=1)
    limit: int = Field(
        features_settings.default_features_limit,
        strict=True,
        ge=1,
        le=features_settings.max_features_per_query,
    )

    @field_validator("intersects", mode="before")
    @classmethod
    def check_position_count(cls, shape):
        """Check ring lengths before geojson-pydantic validates each position."""
        if not isinstance(shape, dict):
            return shape
        rings = shape.get("coordinates")
        if not isinstance(rings, list):
            return shape
        if shape.get("type") == "MultiPolygon":
            rings = chain.from_iterable(
                part for part in rings if isinstance(part, list)
            )
        if sum(len(r) for r in rings if isinstance(r, list)) > _MAX_POSITIONS:
            raise HTTPException(413, _POSITION_LIMIT_DETAIL)
        return shape

    def ewkt(self) -> str:
        """Validate the 2D search bounds before checking topology in PostGIS."""
        shape = self.intersects
        parts = [shape.coordinates] if isinstance(shape, Polygon) else shape.coordinates
        if not parts or not all(parts):
            raise HTTPException(422, "Supply a nonempty polygon.")
        # geojson-pydantic checks ring closure, so the last point covers the first.
        for ring in chain.from_iterable(parts):
            for previous, point in pairwise(ring):
                if len(point) != 2 or not (
                    -180 <= point[0] <= 180 and -90 <= point[1] <= 90
                ):
                    raise HTTPException(422, "Use WGS84 longitude and latitude pairs.")
                if abs(point[0] - previous[0]) > 180:
                    raise HTTPException(
                        422,
                        "Keep each edge within 180° of longitude. Add intermediate "
                        "vertices or split polygons at the date line.",
                    )
        return f"SRID=4326;{shape.wkt}"


@app.post(
    "/collections/{collectionId}/search",
    dependencies=[Depends(_collection_access)],
    response_class=GeoJSONResponse,
    tags=["OGC Features API"],
)
async def search(
    request: Request,
    body: PolygonSearch,
    collection=Depends(_collection),
    offset: int = Query(0, ge=0),
    cursor: str | None = None,
    count: Literal["none", "exact"] = "none",
    f: Literal["geojson"] = "geojson",
):
    """Intersect a spatial v2 collection with a WGS84 polygon. POST the same body to each next link."""
    if collection.dbschema != "api":
        raise HTTPException(404, "Polygon search requires an API v2 collection.")
    if not collection.geometry_column:
        raise HTTPException(422, "Choose a spatial v2 collection.")
    if body.datetime and not collection.datetime_columns:
        raise HTTPException(422, f"{collection.id} has no datetime column.")
    _check_datetime_interval(body.datetime)
    for key in request.query_params:
        if key not in {"offset", "cursor", "count", "f", "tag"} and not key.startswith(
            "utm_"
        ):
            raise HTTPException(422, f"Unsupported search parameter: {key}.")

    # Bind one constant geometry for both the count and the page, just like bbox.
    polygon = body.ewkt()
    async with request.app.state.pool.acquire() as conn:
        if not await conn.fetchval("SELECT ST_IsValid($1::text::geometry)", polygon):
            raise HTTPException(422, "Use a valid polygon without self-intersections.")
    collection._area_filter = Func(
        "ST_Intersects", V(collection.geometry_column.name), polygon
    )
    page = await collection.features(
        request,
        datetime_filter=datetime_query(body.datetime),
        limit=body.limit,
        offset=offset,
        geom=None,
        properties=None,
        simplify=None,
        sortby=None,
        cql_filter=None,
        function_parameters={},
    )
    links = []
    if next_page := getattr(request.state, "next_page", None):
        links.append(
            {"rel": "next", "href": str(next_page), "method": "POST", "merge": True}
        )
    return GeoJSONResponse(
        {
            "type": "FeatureCollection",
            "features": page["items"],
            "links": links,
            "numberMatched": page["matched"],
            "numberReturned": len(page["items"]),
        }
    )


# Register endpoints.
endpoints = Endpoints(
    title=settings.name, templates=templates, collection_dependency=_collection
)
app.include_router(endpoints.router, dependencies=[Depends(_collection_access)])
app.include_router(agent_docs_router)
app.add_middleware(_limit_search_body)
app.add_middleware(AgentDiscoveryMiddleware)


# Set all CORS enabled origins
if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "HEAD", "POST"],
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
    )
    app.state.pool = _SharedPool(app.state.pool, postgres_settings.db_max_conn_size)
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
