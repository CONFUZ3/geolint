"""
Data source connectors for GeoLint: PostGIS databases and OGC web services.

Inputs handled here (all routed through ``load_dataset``):

- ``postgresql://user:pass@host:port/db`` (also ``postgres://``) with a
  ``table`` (``schema.table``) or ``sql`` option, read with
  ``geopandas.read_postgis`` through SQLAlchemy + psycopg2. Needs the optional
  extra ``pip install "geolint[postgis]"``.
- ``WFS:https://...`` and ``OAPIF:https://...`` connection strings, read with
  the GDAL WFS / OGC API Features drivers through pyogrio.
- Plain ``https://.../collections/<id>/items`` URLs, auto-detected as OGC API
  Features when the endpoint answers with a GeoJSON FeatureCollection.

Credentials never appear in reports: every URI or error message that may
contain one passes through :func:`redact` first.
"""

import json
import re
from typing import Dict, List, Optional, Tuple
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import geopandas as gpd

PG_PREFIXES = ("postgresql://", "postgres://", "postgresql+psycopg2://",
               "postgresql+psycopg://")
OGC_PREFIXES = ("WFS:", "OAPIF:")
DEFAULT_MAX_FEATURES = 100_000
IF_EXISTS_CHOICES = ("fail", "replace", "append")

# GeoDataFrame.attrs key holding human-readable notes produced while loading
# (feature cap reached, ignored query parameters, ...). run_validation copies
# them into the report's warnings.
LOAD_NOTES_ATTR = "geolint_load_notes"

_POSTGIS_EXTRA_MSG = (
    "PostGIS support needs extra dependencies that are not installed.\n"
    'Install them with:  pip install "geolint[postgis]"'
)

_URL_CREDENTIALS = re.compile(r"([A-Za-z][A-Za-z0-9+.\-]*://[^/\s:@]*):([^@\s/]*)@")
_KEYWORD_SECRETS = re.compile(r"(?i)\b(password|passwd|pwd)=([^\s&;'\"]+)")
_OAPIF_ITEMS_PATH = re.compile(r"/collections/([^/]+)/items/?$")


# --------------------------------------------------------------------------- #
# Classification and redaction
# --------------------------------------------------------------------------- #

def redact(text) -> str:
    """
    Remove secrets from a URI, connection string or error message.

    ``scheme://user:secret@host`` becomes ``scheme://user:***@host`` and
    ``password=secret`` (libpq keyword form or query parameter) becomes
    ``password=***``.
    """
    if text is None:
        return ""
    text = str(text)
    text = _URL_CREDENTIALS.sub(r"\1:***@", text)
    return _KEYWORD_SECRETS.sub(r"\1=***", text)


def is_postgis_uri(path) -> bool:
    """True for ``postgresql://`` / ``postgres://`` connection URIs."""
    return isinstance(path, str) and path.lower().startswith(PG_PREFIXES)


def is_ogc_uri(path) -> bool:
    """True for GDAL ``WFS:`` / ``OAPIF:`` connection strings."""
    return isinstance(path, str) and path.upper().startswith(OGC_PREFIXES)


def is_source_uri(path) -> bool:
    """True for any non-file source handled by this module by prefix alone."""
    return is_postgis_uri(path) or is_ogc_uri(path)


def looks_like_oapif_items(url) -> bool:
    """True for ``http(s)://.../collections/<id>/items`` URLs."""
    if not isinstance(url, str) or not url.lower().startswith(("http://", "https://")):
        return False
    return bool(_OAPIF_ITEMS_PATH.search(urlsplit(url).path))


def source_display_name(uri: str, *, table: Optional[str] = None,
                        sql: Optional[str] = None, layer: Optional[str] = None,
                        **_ignored) -> str:
    """Short, credential-free name for a source, used as the report file name."""
    if is_postgis_uri(uri):
        _, uri_table, uri_sql = parse_pg_uri(uri)
        table = table or uri_table
        if table:
            return table
        if sql or uri_sql:
            return "sql-query"
        return redact(uri).rstrip("/").rsplit("/", 1)[-1] or "postgis"
    if is_ogc_uri(uri) or looks_like_oapif_items(uri):
        if layer:
            return layer
        match = _OAPIF_ITEMS_PATH.search(urlsplit(uri.split(":", 1)[-1]
                                                  if is_ogc_uri(uri) else uri).path)
        if match:
            return match.group(1)
    tail = redact(uri).split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1]
    return tail or redact(uri)


def _with_notes(gdf: gpd.GeoDataFrame, notes: List[str]) -> gpd.GeoDataFrame:
    if notes:
        gdf.attrs[LOAD_NOTES_ATTR] = list(notes)
    return gdf


# --------------------------------------------------------------------------- #
# Dispatcher used by load_dataset
# --------------------------------------------------------------------------- #

def maybe_load_source(path, *, layer: Optional[str] = None, table: Optional[str] = None,
                      sql: Optional[str] = None,
                      max_features: Optional[int] = None) -> Optional[gpd.GeoDataFrame]:
    """
    Load ``path`` when it is a database or web-service source, else return None.

    Raises:
        ValueError: ``table``/``sql`` given for a non-PostGIS input, or bad options.
        ConnectionError: The server could not be reached or rejected the request.
        ImportError: PostGIS extras are missing.
    """
    if not isinstance(path, str):
        path = str(path)
    if is_postgis_uri(path):
        return read_postgis(path, table=table, sql=sql, max_features=max_features)
    if table or sql:
        raise ValueError("--table / --sql need a postgresql:// input")
    if is_ogc_uri(path):
        return read_ogc(path, layer=layer, max_features=max_features)
    if looks_like_oapif_items(path) and probe_geojson(path):
        conn, collection, notes = oapif_from_items_url(path)
        gdf = read_ogc(conn, layer=layer or collection, max_features=max_features)
        notes = notes + gdf.attrs.get(LOAD_NOTES_ATTR, [])
        return _with_notes(gdf, notes)
    return None


# --------------------------------------------------------------------------- #
# PostGIS
# --------------------------------------------------------------------------- #

def _pg_driver() -> Optional[str]:
    """SQLAlchemy driver name for the installed PostgreSQL DB-API module."""
    import importlib.util

    if importlib.util.find_spec("psycopg2") is not None:
        return "psycopg2"
    if importlib.util.find_spec("psycopg") is not None:
        return "psycopg"
    return None


def _require_postgis():
    try:
        import sqlalchemy
    except ImportError as exc:
        raise ImportError(_POSTGIS_EXTRA_MSG) from exc
    if _pg_driver() is None:
        raise ImportError(_POSTGIS_EXTRA_MSG)
    return sqlalchemy


def parse_pg_uri(uri: str) -> Tuple[str, Optional[str], Optional[str]]:
    """
    Split a PostGIS URI into (connection URI, table, sql).

    ``table`` and ``sql`` may be given as query parameters
    (``...?table=public.roads``); they are removed from the connection URI so
    libpq never sees them. ``postgres://`` is normalized to ``postgresql://``.
    """
    parts = urlsplit(uri)
    scheme = parts.scheme.lower()
    if scheme == "postgres":
        scheme = "postgresql"
    table = sql = None
    kept = []
    for key, value in parse_qsl(parts.query, keep_blank_values=True):
        if key == "table":
            table = value or None
        elif key == "sql":
            sql = value or None
        else:
            kept.append((key, value))
    conn = urlunsplit((scheme, parts.netloc, parts.path, urlencode(kept), ""))
    return conn, table, sql


def split_table_name(name: str) -> Tuple[Optional[str], str]:
    """Split ``schema.table`` (quotes allowed) into (schema or None, table)."""
    name = name.strip()
    if not name:
        raise ValueError("Empty table name")
    m = re.fullmatch(r'(?:"((?:[^"]|"")+)"|([^."]+))(?:\.(?:"((?:[^"]|"")+)"|([^."]+)))?', name)
    if not m:
        raise ValueError(f"Invalid table name: {name!r} (expected schema.table)")
    first = (m.group(1) or "").replace('""', '"') or m.group(2)
    second = (m.group(3) or "").replace('""', '"') or m.group(4)
    if second is None:
        return None, first
    return first, second


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _engine(conn_uri: str):
    sqlalchemy = _require_postgis()
    url = sqlalchemy.engine.make_url(conn_uri)
    if url.drivername == "postgresql":
        # SQLAlchemy 2.1 defaults to psycopg 3; use whichever driver is installed.
        url = url.set(drivername=f"postgresql+{_pg_driver()}")
    connect_args = {}
    if "connect_timeout" not in url.query:
        connect_args["connect_timeout"] = 15
    return sqlalchemy.create_engine(url, connect_args=connect_args, poolclass=sqlalchemy.pool.NullPool)


def _wrap_db_error(exc: Exception, action: str) -> Exception:
    """Turn a SQLAlchemy/psycopg2 error into a redacted, caller-friendly one."""
    orig = getattr(exc, "orig", None)
    message = redact(str(orig if orig is not None else exc)).strip()
    message = message.split("\n(Background on this error", 1)[0]
    try:
        import sqlalchemy
        if isinstance(exc, (sqlalchemy.exc.OperationalError, sqlalchemy.exc.InterfaceError)):
            return ConnectionError(f"PostGIS {action} failed: {message}")
    except ImportError:  # pragma: no cover
        pass
    return ValueError(f"PostGIS {action} failed: {message}")


def detect_geometry_column(conn, schema: Optional[str], table: str) -> Tuple[str, str, int]:
    """
    Look up a table's geometry column in PostGIS ``geometry_columns``.

    Returns (schema, column, srid). Without a schema the first match on the
    connection's search path wins.
    """
    sqlalchemy = _require_postgis()
    if schema is None:
        stmt = sqlalchemy.text(
            "SELECT f_table_schema, f_geometry_column, srid FROM geometry_columns "
            "WHERE f_table_name = :t AND f_table_schema = ANY (current_schemas(false)) "
            "ORDER BY array_position(current_schemas(false), f_table_schema::name), "
            "f_geometry_column"
        )
        rows = conn.execute(stmt, {"t": table}).fetchall()
    else:
        stmt = sqlalchemy.text(
            "SELECT f_table_schema, f_geometry_column, srid FROM geometry_columns "
            "WHERE f_table_name = :t AND f_table_schema = :s ORDER BY f_geometry_column"
        )
        rows = conn.execute(stmt, {"t": table, "s": schema}).fetchall()
    if not rows:
        where = f"{schema}.{table}" if schema else table
        raise ValueError(
            f"No geometry column registered for table {where} in geometry_columns "
            "(does the table exist and have a PostGIS geometry column?)"
        )
    return str(rows[0][0]), str(rows[0][1]), int(rows[0][2] or 0)


def _query_geometry_column(conn, sql: str) -> str:
    """Find the first geometry-typed column returned by an arbitrary query."""
    sqlalchemy = _require_postgis()
    oids = {
        int(r[0]) for r in conn.execute(sqlalchemy.text(
            "SELECT oid FROM pg_type WHERE typname IN ('geometry', 'geography')"
        )).fetchall()
    }
    if not oids:
        raise ValueError("The PostGIS extension is not installed in this database")
    result = conn.execute(sqlalchemy.text(f"SELECT * FROM ({sql}) AS _geolint_q LIMIT 0"))
    description = result.cursor.description or []
    for col in description:
        if int(col.type_code) in oids:
            return col.name
    raise ValueError("The SQL query returns no geometry column")


def read_postgis(uri: str, *, table: Optional[str] = None, sql: Optional[str] = None,
                 geom_col: Optional[str] = None,
                 max_features: Optional[int] = None) -> gpd.GeoDataFrame:
    """
    Read a PostGIS table or query into a GeoDataFrame.

    Args:
        uri: ``postgresql://user:pass@host:port/db`` (``table``/``sql`` may also
            be given as query parameters).
        table: ``schema.table`` or ``table`` (search path).
        sql: Arbitrary SELECT returning a geometry column.
        geom_col: Geometry column; detected automatically when omitted
            (``geometry_columns`` for tables, the result type for queries).
        max_features: Optional row cap (``LIMIT``); None or 0 means no cap.
    """
    sqlalchemy = _require_postgis()
    conn_uri, uri_table, uri_sql = parse_pg_uri(uri)
    table = table or uri_table
    sql = sql or uri_sql
    if table and sql:
        raise ValueError("Give either a table or an SQL query for PostGIS input, not both")
    if not table and not sql:
        raise ValueError("PostGIS input needs a table (--table schema.name) or a query (--sql)")

    notes: List[str] = []
    srid = 0
    try:
        engine = _engine(conn_uri)
    except ImportError:
        raise
    except Exception as exc:
        raise ValueError(f"Invalid PostGIS URI {redact(uri)}: {redact(exc)}") from None
    try:
        with engine.connect() as conn:
            if table:
                schema, name = split_table_name(table)
                schema, detected, srid = detect_geometry_column(conn, schema, name)
                geom_col = geom_col or detected
                query = f"SELECT * FROM {_quote_ident(schema)}.{_quote_ident(name)}"
            else:
                query = sql.strip().rstrip(";").strip()
                geom_col = geom_col or _query_geometry_column(conn, query)
            if max_features:
                query = f"SELECT * FROM ({query}) AS _geolint_q LIMIT {int(max_features)}"
            gdf = gpd.read_postgis(sqlalchemy.text(query), conn, geom_col=geom_col)
    except (ValueError, ImportError):
        raise
    except sqlalchemy.exc.SQLAlchemyError as exc:
        raise _wrap_db_error(exc, "read") from None
    finally:
        engine.dispose()

    if gdf.crs is None and srid > 0:
        gdf = gdf.set_crs(srid, allow_override=True)
    if max_features and len(gdf) >= int(max_features):
        notes.append(
            f"Feature cap reached: read the first {int(max_features)} rows; "
            "use --max-features to raise the limit"
        )
    return _with_notes(gdf, notes)


def write_postgis(gdf: gpd.GeoDataFrame, uri: str, *, table: Optional[str] = None,
                  if_exists: str = "fail") -> Dict:
    """
    Write a GeoDataFrame to a PostGIS table with ``GeoDataFrame.to_postgis``.

    Returns:
        Dict with ``target`` (credential-free description), ``schema``,
        ``table``, ``rows`` and ``notes``.
    """
    sqlalchemy = _require_postgis()
    try:
        import geoalchemy2  # noqa: F401  (needed by to_postgis)
    except ImportError as exc:
        raise ImportError(_POSTGIS_EXTRA_MSG) from exc
    if if_exists not in IF_EXISTS_CHOICES:
        raise ValueError(f"if_exists must be one of {', '.join(IF_EXISTS_CHOICES)}")
    conn_uri, uri_table, _ = parse_pg_uri(uri)
    table = table or uri_table
    if not table:
        raise ValueError("PostGIS output needs a target table (--output-table schema.name)")
    schema, name = split_table_name(table)

    notes: List[str] = []
    if gdf.crs is None:
        notes.append("PostGIS output: input has no CRS; geometries written without an SRID")
    elif gdf.crs.to_epsg() is None:
        notes.append("PostGIS output: CRS has no EPSG code; PostGIS SRID may be unset")

    engine = _engine(conn_uri)
    try:
        gdf.to_postgis(name, engine, schema=schema, if_exists=if_exists, index=False)
        if schema is None:
            with engine.connect() as conn:
                schema = conn.execute(sqlalchemy.text("SELECT current_schema()")).scalar()
    except sqlalchemy.exc.SQLAlchemyError as exc:
        raise _wrap_db_error(exc, "write") from None
    except ValueError as exc:
        raise ValueError(f"PostGIS write failed: {redact(exc)}") from None
    finally:
        engine.dispose()

    target = f"{redact(conn_uri)} table {schema}.{name}"
    return {"target": target, "schema": schema, "table": name,
            "rows": int(len(gdf)), "if_exists": if_exists, "notes": notes}


# --------------------------------------------------------------------------- #
# OGC web services (WFS, OGC API Features)
# --------------------------------------------------------------------------- #

def _normalize_ogc(uri: str) -> str:
    prefix, rest = uri.split(":", 1)
    return f"{prefix.upper()}:{rest}"


def probe_geojson(url: str, timeout: float = 15.0, max_bytes: int = 20_000_000) -> bool:
    """True when ``url`` (fetched with ``limit=1``) answers with a GeoJSON FeatureCollection."""
    import urllib.request

    parts = urlsplit(url)
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k != "limit"]
    query.append(("limit", "1"))
    probe = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), ""))
    req = urllib.request.Request(
        probe, headers={"Accept": "application/geo+json, application/json;q=0.9",
                        "User-Agent": "geolint"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            body = resp.read(max_bytes)
        doc = json.loads(body.decode("utf-8"))
    except Exception:
        return False
    return isinstance(doc, dict) and doc.get("type") == "FeatureCollection"


def oapif_from_items_url(url: str) -> Tuple[str, str, List[str]]:
    """
    Convert ``.../collections/<id>/items[?...]`` into a GDAL ``OAPIF:`` connection.

    Returns (connection string, collection id, notes). Query parameters are not
    forwarded by GDAL; any besides ``limit`` and ``f`` are reported as ignored.
    """
    parts = urlsplit(url)
    match = _OAPIF_ITEMS_PATH.search(parts.path)
    collection = match.group(1)
    coll_path = parts.path[: match.start()] + f"/collections/{collection}"
    conn = "OAPIF:" + urlunsplit((parts.scheme, parts.netloc, coll_path, "", ""))
    ignored = [k for k, _ in parse_qsl(parts.query) if k not in ("limit", "f")]
    notes = []
    if ignored:
        notes.append(
            "OGC API Features: query parameter(s) ignored when reading through GDAL: "
            + ", ".join(sorted(set(ignored)))
        )
    return conn, collection, notes


def read_ogc(uri: str, *, layer: Optional[str] = None,
             max_features: Optional[int] = None) -> gpd.GeoDataFrame:
    """
    Read a WFS / OGC API Features layer through the GDAL drivers.

    Args:
        uri: ``WFS:https://...`` or ``OAPIF:https://...``.
        layer: Feature type (WFS typename) or collection id. Required when the
            service publishes more than one layer. A WFS typename may be given
            without its namespace prefix.
        max_features: Safety cap on the number of features read. None uses
            DEFAULT_MAX_FEATURES; 0 disables the cap.
    """
    import pyogrio

    conn = _normalize_ogc(uri)
    try:
        layers = [str(row[0]) for row in pyogrio.list_layers(conn)]
    except Exception as exc:
        raise ConnectionError(f"Could not open {redact(conn)}: {redact(exc)}") from None
    if not layers:
        raise ValueError(f"{redact(conn)} publishes no feature layers")

    if layer is None:
        if len(layers) > 1:
            shown = ", ".join(layers[:20]) + (" ..." if len(layers) > 20 else "")
            raise ValueError(
                f"The service publishes {len(layers)} layers; choose one with "
                f"--source-layer: {shown}"
            )
        layer = layers[0]
    elif layer not in layers:
        matches = [name for name in layers if name.split(":")[-1] == layer]
        if len(matches) != 1:
            shown = ", ".join(layers[:20]) + (" ..." if len(layers) > 20 else "")
            raise ValueError(f"Layer {layer!r} not found; available: {shown}")
        layer = matches[0]

    cap = DEFAULT_MAX_FEATURES if max_features is None else int(max_features)
    if cap < 0:
        raise ValueError("max_features must be >= 0")
    try:
        gdf = pyogrio.read_dataframe(conn, layer=layer,
                                     max_features=(cap + 1) if cap else None)
    except Exception as exc:
        raise ConnectionError(f"Could not read layer {layer!r} from {redact(conn)}: "
                              f"{redact(exc)}") from None

    notes: List[str] = []
    if cap and len(gdf) > cap:
        gdf = gdf.iloc[:cap].copy()
        notes.append(
            f"Feature cap reached: read the first {cap} features of {layer}; "
            "use --max-features to raise the limit (0 disables it)"
        )
    return _with_notes(gdf, notes)
