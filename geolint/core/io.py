"""
Dataset writing helpers for GeoLint.

Resolves output formats and saves GeoDataFrames to disk in the
supported formats (GeoPackage, GeoJSON, zipped Shapefile, Parquet, plus
FlatGeobuf, KML, CSV/WKT, File Geodatabase, GML, DXF and MapInfo TAB).
Also hosts the readers for the extended GDAL input formats.
"""

import json
import os
import re
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Union

import geopandas as gpd

SUPPORTED_OUTPUT_FORMATS = {"gpkg", "geojson", "shp", "parquet"}
FORMAT_EXTENSIONS = {
    "gpkg": ".gpkg",
    "geojson": ".geojson",
    "shp": ".zip",
    "parquet": ".parquet",
}

# Aliases accepted when a format is given explicitly.
_FORMAT_ALIASES = {
    "shapefile": "shp",
    "zip": "shp",
    "json": "geojson",
}

# Mapping from file suffix to canonical format.
_SUFFIX_FORMATS = {
    ".gpkg": "gpkg",
    ".geojson": "geojson",
    ".json": "geojson",
    ".zip": "shp",
    ".shp": "shp",
    ".parquet": "parquet",
}

# Extended output formats written through pyogrio / GDAL drivers.
_EXTENDED_OUTPUT_DRIVERS = {
    "fgb": "FlatGeobuf",
    "kml": "KML",
    "csv": "CSV",
    "gdb": "OpenFileGDB",
    "gml": "GML",
    "dxf": "DXF",
    "tab": "MapInfo File",
}
SUPPORTED_OUTPUT_FORMATS |= set(_EXTENDED_OUTPUT_DRIVERS)
FORMAT_EXTENSIONS.update({
    "fgb": ".fgb",
    "kml": ".kml",
    "csv": ".csv",
    "gdb": ".gdb",
    "gml": ".gml",
    "dxf": ".dxf",
    "tab": ".tab",
})
_FORMAT_ALIASES.update({
    "flatgeobuf": "fgb",
    "filegdb": "gdb",
    "openfilegdb": "gdb",
    "mapinfo": "tab",
})
_SUFFIX_FORMATS.update({
    ".fgb": "fgb",
    ".kml": "kml",
    ".csv": "csv",
    ".gdb": "gdb",
    ".gml": "gml",
    ".dxf": "dxf",
    ".tab": "tab",
})

# Human-readable descriptions used by ``geolint info --list-formats``.
OUTPUT_FORMAT_DESCRIPTIONS = {
    "gpkg": "GeoPackage (.gpkg)",
    "geojson": "GeoJSON (.geojson)",
    "shp": "ESRI Shapefile, zipped (.zip)",
    "parquet": "GeoParquet (.parquet)",
    "fgb": "FlatGeobuf (.fgb)",
    "kml": "KML (.kml), reprojected to EPSG:4326",
    "csv": "CSV with a WKT geometry column (.csv)",
    "gdb": "Esri File Geodatabase via OpenFileGDB (.gdb directory)",
    "gml": "GML (.gml + .xsd)",
    "dxf": "AutoCAD DXF (.dxf), geometry only",
    "tab": "MapInfo TAB (.tab + .dat/.map/.id)",
}

# Readable inputs. Keys are suffixes (or name endings); values describe them.
SUPPORTED_INPUT_FORMATS = {
    ".gpkg": "GeoPackage (multi-layer)",
    ".geojson": "GeoJSON",
    ".json": "GeoJSON",
    ".zip": "Zipped Shapefile (or zipped File Geodatabase)",
    ".shp": "ESRI Shapefile",
    ".parquet": "GeoParquet",
    ".csv": "CSV with lon/lat columns or a WKT geometry column",
    ".kml": "KML",
    ".kmz": "KMZ (zipped KML)",
    ".fgb": "FlatGeobuf",
    ".gml": "GML",
    ".gpx": "GPX (first non-empty of tracks/routes/waypoints by default)",
    ".dxf": "AutoCAD DXF",
    ".tab": "MapInfo TAB",
    ".gdb": "Esri File Geodatabase directory (multi-layer)",
    ".gdb.zip": "Zipped Esri File Geodatabase",
}

# Non-file data sources (see geolint.core.sources).
SUPPORTED_SOURCES = {
    "postgresql://": "PostGIS table or query (needs geolint[postgis]); use --table or --sql",
    "WFS:": "OGC Web Feature Service (GDAL WFS driver); use --source-layer",
    "OAPIF:": "OGC API Features (GDAL OAPIF driver); use --source-layer",
    "https://.../collections/X/items": "OGC API Features items URL, auto-detected",
    "s3:// gs:// http(s)://": "Remote files via GDAL /vsi or pyarrow",
}

# Suffixes routed to ``read_vector_file`` by ``load_dataset``.
EXTENDED_INPUT_SUFFIXES = (".fgb", ".gml", ".gpx", ".dxf", ".tab", ".gdb", ".kmz")

# GPX layers tried, in order, when no layer is requested.
_GPX_LAYER_PREFERENCE = ("tracks", "routes", "waypoints", "track_points", "route_points")

# Candidate names for a WKT geometry column in CSV input.
_WKT_COLUMN_NAMES = ("wkt", "geometry", "geom", "the_geom", "wkt_geom")


def list_formats() -> Dict[str, Dict[str, str]]:
    """Return the supported input formats, output formats and data sources."""
    return {
        "input": dict(SUPPORTED_INPUT_FORMATS),
        "output": {k: OUTPUT_FORMAT_DESCRIPTIONS.get(k, k)
                   for k in sorted(SUPPORTED_OUTPUT_FORMATS)},
        "sources": dict(SUPPORTED_SOURCES),
    }


def is_extended_input(path: Union[str, Path]) -> bool:
    """True for local inputs handled by ``read_vector_file`` (new GDAL formats)."""
    name = Path(path).name.lower()
    return name.endswith(".gdb.zip") or Path(path).suffix.lower() in EXTENDED_INPUT_SUFFIXES


def _pick_gpx_layer(path: Path) -> Optional[str]:
    """Pick the first non-empty GPX layer, preferring tracks, routes, waypoints."""
    import pyogrio

    try:
        available = [str(row[0]) for row in pyogrio.list_layers(path)]
    except Exception:
        return None
    for name in _GPX_LAYER_PREFERENCE:
        if name not in available:
            continue
        try:
            info = pyogrio.read_info(path, layer=name, force_feature_count=True)
            if info.get("features", 0) > 0:
                return name
        except Exception:
            continue
    return None


def read_vector_file(path: Union[str, Path], layer: Optional[str] = None) -> gpd.GeoDataFrame:
    """
    Read a local vector file through pyogrio / GDAL.

    Handles the extended input formats (FlatGeobuf, GML, GPX, DXF, MapInfo TAB,
    File Geodatabase directories and ``.gdb.zip`` archives, KMZ) and any other
    GDAL-readable file when an explicit ``layer`` is requested.
    """
    path = Path(path)
    if layer is None and path.suffix.lower() == ".gpx":
        layer = _pick_gpx_layer(path)
    try:
        if layer is not None:
            gdf = gpd.read_file(path, layer=layer)
        else:
            gdf = gpd.read_file(path)
    except Exception as exc:
        raise ValueError(f"Could not read {path.name}: {exc}") from exc
    if path.suffix.lower() in (".kml", ".kmz", ".gpx") and gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    return gdf


def find_wkt_column(columns) -> Optional[str]:
    """Return the CSV column that likely holds WKT geometry, if any."""
    lower = {str(c).lower(): c for c in columns}
    for name in _WKT_COLUMN_NAMES:
        if name in lower:
            return lower[name]
    return None


def frame_from_wkt_csv(df, wkt_col: str, crs=None) -> gpd.GeoDataFrame:
    """
    Build a GeoDataFrame from a DataFrame with a WKT geometry column.

    ``crs`` comes from a sidecar ``.prj`` when one exists; otherwise the CRS is
    left unset (CSV has no standard place to store it).
    """
    import shapely

    values = df[wkt_col].astype(object).where(df[wkt_col].notna(), None)
    try:
        geoms = shapely.from_wkt(values.to_numpy(), on_invalid="raise")
    except Exception as exc:
        raise ValueError(f"Column '{wkt_col}' does not hold valid WKT: {exc}") from exc
    rest = df.drop(columns=[wkt_col])
    return gpd.GeoDataFrame(rest, geometry=gpd.GeoSeries(geoms, index=df.index), crs=crs)


def resolve_format(output_path: Union[str, Path], fmt: Optional[str] = None) -> str:
    """
    Resolve the canonical output format for a dataset.

    Args:
        output_path: Destination path used to infer the format when ``fmt``
            is not provided.
        fmt: Optional explicit format. Accepts canonical names and aliases
            ("shapefile"/"zip" -> "shp", "json" -> "geojson").

    Returns:
        The canonical format string (one of SUPPORTED_OUTPUT_FORMATS).

    Raises:
        ValueError: If an explicit ``fmt`` is not a supported format.
    """
    if fmt is not None:
        fmt = fmt.lower()
        fmt = _FORMAT_ALIASES.get(fmt, fmt)
        if fmt not in SUPPORTED_OUTPUT_FORMATS:
            raise ValueError(f"Unsupported output format: {fmt}")
        return fmt

    from geolint.core.sources import is_postgis_uri
    if is_postgis_uri(output_path):
        return "postgis"

    suffix = Path(output_path).suffix.lower()
    return _SUFFIX_FORMATS.get(suffix, "gpkg")


def save_dataset(
    gdf: gpd.GeoDataFrame,
    output_path: Union[str, Path],
    fmt: Optional[str] = None,
    export_info: Optional[dict] = None,
    *,
    notes: Optional[List[str]] = None,
    table: Optional[str] = None,
    if_exists: str = "fail",
) -> Path:
    """
    Save a GeoDataFrame to disk in the resolved format.

    Args:
        gdf: GeoDataFrame to write. Must not be empty.
        output_path: Destination path (str or Path).
        fmt: Optional explicit format override (see ``resolve_format``).
        export_info: Optional dict filled in with details of the export. For
            shapefiles: ``encoding`` ('UTF-8', also written to a .cpg),
            ``field_map`` (every column -> DBF name), ``renamed_fields`` (only
            the names that changed) and ``fieldmap_file`` (JSON written into
            the zip when any name changed, else None).
        notes: Optional list that receives human-readable notes about lossy
            or automatic conversions (KML reprojection, DXF attribute loss,
            CRS not stored in CSV, ...).
        table: Target ``schema.table`` when ``output_path`` is a PostGIS URI.
        if_exists: PostGIS behaviour for an existing table
            ('fail', 'replace' or 'append').

    Returns:
        The Path actually written. For the "shp" format this is the ``.zip``
        path containing the shapefile and its sidecar files.

    Raises:
        ValueError: If ``gdf`` is empty or the format cannot be resolved.
    """
    if gdf.empty:
        raise ValueError("Cannot save an empty dataset")

    fmt = resolve_format(output_path, fmt)
    if export_info is not None:
        export_info['format'] = fmt

    if fmt == "postgis":
        from geolint.core.sources import write_postgis
        info = write_postgis(gdf, str(output_path), table=table, if_exists=if_exists)
        if notes is not None:
            notes.extend(info.get("notes", []))
        return info["target"]

    if fmt in _EXTENDED_OUTPUT_DRIVERS:
        return _save_extended(gdf, Path(output_path), fmt, notes)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if fmt == "gpkg":
        gdf.to_file(output_path, driver="GPKG")
        return output_path

    if fmt == "geojson":
        gdf.to_file(output_path, driver="GeoJSON")
        return output_path

    if fmt == "parquet":
        gdf.to_parquet(output_path)
        return output_path

    # fmt == "shp": produce a zipped shapefile.
    if output_path.suffix.lower() != ".zip":
        output_path = output_path.with_suffix(".zip")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as temp_dir:
        shapefile_path = Path(temp_dir) / "data.shp"
        # Deterministic 10-char DBF names (instead of GDAL laundering) and an
        # explicit UTF-8 .cpg so readers decode text correctly.
        from geolint.core.attributes import shapefile_field_map
        geom_name = gdf.geometry.name
        attr_cols = [c for c in gdf.columns if c != geom_name]
        field_map = shapefile_field_map(attr_cols)
        rename = {c: field_map[str(c)] for c in attr_cols if field_map[str(c)] != c}
        renamed = {str(c): n for c, n in rename.items() if str(c) != n}
        to_write = gdf.rename(columns=rename) if rename else gdf
        to_write.to_file(shapefile_path, driver="ESRI Shapefile", encoding="UTF-8")
        (Path(temp_dir) / "data.cpg").write_text("UTF-8", encoding="ascii")
        fieldmap_file = None
        if renamed:
            fieldmap_file = "data_fieldmap.json"
            with open(Path(temp_dir) / fieldmap_file, "w", encoding="utf-8") as fh:
                json.dump({"field_map": field_map, "renamed_fields": renamed},
                          fh, indent=2, ensure_ascii=False)
        if export_info is not None:
            export_info.update({
                "encoding": "UTF-8",
                "cpg_written": True,
                "field_map": field_map,
                "renamed_fields": renamed,
                "fieldmap_file": fieldmap_file,
            })

        with zipfile.ZipFile(output_path, "w") as zipf:
            for file in os.listdir(temp_dir):
                zipf.write(os.path.join(temp_dir, file), file)

    return output_path


def _crs_label(gdf: gpd.GeoDataFrame) -> str:
    if gdf.crs is None:
        return "(none)"
    epsg = gdf.crs.to_epsg()
    return f"EPSG:{epsg}" if epsg else gdf.crs.to_string()


def _layer_name(path: Path) -> str:
    """Sanitized layer name for formats with strict naming rules (FileGDB)."""
    stem = path.name[: -len(path.suffix)] if path.suffix else path.name
    name = re.sub(r"[^0-9A-Za-z_]", "_", stem) or "layer"
    if not name[0].isalpha():
        name = "L_" + name
    return name[:160]


def _remove_existing(path: Path, sidecars=()) -> None:
    """Remove a previous single-file output (and sidecars) so GDAL can recreate it."""
    for candidate in (path, *(path.with_suffix(s) for s in sidecars)):
        if candidate.is_file():
            candidate.unlink()


def _save_extended(gdf: gpd.GeoDataFrame, output_path: Path, fmt: str,
                   notes: Optional[List[str]]) -> Path:
    """Write ``gdf`` with one of the extended GDAL drivers."""
    if notes is None:
        notes = []
    ext = FORMAT_EXTENSIONS[fmt]
    if output_path.suffix.lower() != ext:
        output_path = output_path.with_suffix(ext)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    driver = _EXTENDED_OUTPUT_DRIVERS[fmt]
    kwargs: Dict = {}

    if fmt == "kml":
        if gdf.crs is None:
            notes.append("KML output: input has no CRS; coordinates were written "
                         "unchanged and assumed to be EPSG:4326")
        elif gdf.crs.to_epsg() != 4326:
            notes.append(f"KML output: reprojected from {_crs_label(gdf)} to "
                         "EPSG:4326 (KML requires WGS84 longitude/latitude)")
            gdf = gdf.to_crs("EPSG:4326")
        _remove_existing(output_path)

    elif fmt == "csv":
        kwargs["layer_options"] = {"GEOMETRY": "AS_WKT"}
        if "WKT" in gdf.columns:
            gdf = gdf.drop(columns=["WKT"])
            notes.append("CSV output: existing attribute column 'WKT' was dropped "
                         "because the geometry is written to that column")
        msg = "CSV output: geometry written as WKT in column 'WKT'"
        if gdf.crs is not None:
            msg += (f"; the CRS ({_crs_label(gdf)}) is stored in a sidecar "
                    f"{output_path.with_suffix('.prj').name} (keep it next to the CSV)")
        notes.append(msg)
        _remove_existing(output_path, (".prj",))
        if gdf.crs is not None:
            output_path.with_suffix(".prj").write_text(gdf.crs.to_wkt(), encoding="utf-8")

    elif fmt == "dxf":
        dropped = [str(c) for c in gdf.columns if c != gdf.geometry.name]
        if dropped:
            notes.append("Warning: DXF output keeps geometry only; dropped "
                         f"{len(dropped)} attribute column(s): {', '.join(dropped)}")
        if gdf.crs is not None:
            notes.append(f"DXF output: the CRS ({_crs_label(gdf)}) is not stored in the file")
        gdf = gdf[[gdf.geometry.name]]
        missing = gdf.geometry.isna() | gdf.geometry.is_empty
        if missing.any():
            notes.append(f"DXF output: skipped {int(missing.sum())} feature(s) with "
                         "null or empty geometry (DXF cannot store them)")
            gdf = gdf[~missing]
            if gdf.empty:
                raise ValueError("Cannot save an empty dataset")
        _remove_existing(output_path)

    elif fmt == "fgb":
        nulls = int(gdf.geometry.isna().sum())
        if nulls:
            kwargs["layer_options"] = {"SPATIAL_INDEX": "NO"}
            notes.append(f"FlatGeobuf output: written without a spatial index because "
                         f"{nulls} feature(s) have null geometry")
        elif len(gdf) > 1:
            notes.append("FlatGeobuf output: features are stored in spatial-index "
                         "order, which can differ from the input row order")

    elif fmt == "gdb":
        types = set(gdf.geometry[gdf.geometry.notna()].geom_type.unique())
        base_types = {t.replace("Multi", "") for t in types}
        if len(types) > 1 and len(base_types) == 1:
            kwargs["promote_to_multi"] = True
        if len(base_types) > 1:
            raise ValueError(
                "File Geodatabase layers hold a single geometry type; found "
                f"{', '.join(sorted(base_types))}. Split the data by geometry type "
                "or choose another format"
            )
        kwargs["layer"] = _layer_name(output_path)
        kwargs["layer_options"] = {"TARGET_ARCGIS_VERSION": "ARCGIS_PRO_3_2_OR_LATER"}

    elif fmt == "tab":
        # MapInfo stores integer coordinates inside BOUNDS; derive tight bounds
        # from the data so precision is not lost to the CRS default extent.
        geoms = gdf.geometry[gdf.geometry.notna() & ~gdf.geometry.is_empty]
        if len(geoms):
            minx, miny, maxx, maxy = (float(v) for v in geoms.total_bounds)
            pad = max(maxx - minx, maxy - miny, 1e-6) * 0.01
            kwargs["layer_options"] = {
                "BOUNDS": f"{minx - pad!r},{miny - pad!r},{maxx + pad!r},{maxy + pad!r}"
            }
        _remove_existing(output_path, (".dat", ".map", ".id", ".ind"))

    elif fmt == "gml":
        _remove_existing(output_path, (".xsd", ".gfs"))

    gdf.to_file(output_path, driver=driver, **kwargs)
    return output_path
