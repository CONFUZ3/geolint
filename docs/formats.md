# File formats and data sources

GeoLint reads and writes vector data through pyogrio / GDAL. Besides files,
it can validate and repair data straight from a PostGIS database or an OGC web
service (WFS, OGC API Features).

Run `geolint info --list-formats` (add `--json` for machine output) to see
everything supported by your installation.

## Input formats

| Input | Notes |
|---|---|
| `.gpkg` | GeoPackage. Multi-layer files switch `validate` to multi-layer mode unless `--source-layer` picks one layer. |
| `.geojson`, `.json` | GeoJSON |
| `.zip` | Zipped Shapefile. A zip holding a `*.gdb` folder is read as a File Geodatabase. |
| `.shp` | Shapefile (sidecars next to it) |
| `.parquet` | GeoParquet |
| `.csv` | Either lon/lat columns (`lon`/`lng`/`longitude`/`x` and `lat`/`latitude`/`y`, read as EPSG:4326) or a WKT column (`WKT`, `geometry`, `geom`, `the_geom`, `wkt_geom`). A sidecar `.prj` next to a WKT CSV supplies the CRS. lon/lat columns win when both exist. |
| `.kml`, `.kmz` | KML / zipped KML (EPSG:4326) |
| `.fgb` | FlatGeobuf |
| `.gml` | GML (an `.xsd` next to it is used when present) |
| `.gpx` | GPX. By default the first non-empty layer of `tracks`, `routes`, `waypoints`, `track_points`, `route_points` is read. Use `--source-layer waypoints` (etc.) to choose. |
| `.dxf` | AutoCAD DXF (geometry plus DXF entity fields such as `Layer`) |
| `.tab` | MapInfo TAB (keep `.dat`, `.map`, `.id` next to it) |
| `.gdb` | Esri File Geodatabase directory. Multi-layer like GeoPackage. |
| `.gdb.zip` | Zipped File Geodatabase |

`--source-layer NAME` selects a layer of any multi-layer file (GPX, GDB,
GeoPackage) for `validate`, `info` and `fix`.

## Output formats

`geolint fix -o PATH [-f FORMAT]` and `geolint batch -o DIR [-f FORMAT]`
accept these formats. Without `-f`, `fix` infers the format from the output
extension (unknown extensions fall back to GeoPackage). With `-f`, the output
extension is corrected to match the format (for example `-f fgb -o out.data`
writes `out.fgb`).

| `-f` | Extension | What to know |
|---|---|---|
| `gpkg` | `.gpkg` | GeoPackage |
| `geojson` | `.geojson` | GeoJSON |
| `shp` | `.zip` | Zipped Shapefile (unchanged behaviour) |
| `parquet` | `.parquet` | GeoParquet |
| `fgb` | `.fgb` | FlatGeobuf. Features are stored in spatial-index order, so row order can change. If any geometry is null, the file is written without a spatial index (FlatGeobuf cannot index null geometries). |
| `kml` | `.kml` | Always EPSG:4326. Data in another CRS is reprojected automatically and the report says so (`output.notes` in `--json`, `Note:` lines in text mode). A `name` column becomes the KML `<name>` element (read back as `Name`); an `id` column may come back as `id2`. |
| `csv` | `.csv` | Geometry is written as WKT in the first column, `WKT` (GDAL `GEOMETRY=AS_WKT`). CSV has no CRS field, so GeoLint writes the CRS to a sidecar `.prj` and reads it back from there. An existing attribute column called `WKT` is dropped. |
| `gdb` | `.gdb` (directory) | Esri File Geodatabase via the OpenFileGDB driver. The layer is named after the file stem (sanitized, e.g. `2024 data.gdb` gives layer `L_2024_data`). A layer holds one geometry type: Polygon and MultiPolygon mixes are promoted to Multi, while points mixed with lines (or polygons) are rejected with a clear error. 64-bit integers are kept as integers. |
| `gml` | `.gml` (+ `.xsd`) | GML with an application schema. Attributes and CRS survive. |
| `dxf` | `.dxf` | Geometry only. All attribute columns are dropped and the report carries a `Warning: DXF output keeps geometry only` note listing them. The CRS is not stored. Null or empty geometries are skipped; multipart geometries may come back as separate entities. |
| `tab` | `.tab` (+ `.dat`, `.map`, `.id`) | MapInfo TAB. GeoLint sets the layer `BOUNDS` from the data extent so coordinates keep their precision (MapInfo stores integer coordinates inside the bounds). |

An existing output file is overwritten (for `.tab`, `.gml` and `.csv` the
sidecar files are replaced too; for `.gdb` the layer inside the geodatabase is
replaced and other layers are kept).

### Notes in reports

`geolint fix --json` adds an `output` block:

```json
"output": {
  "path": "out.kml",
  "format": "kml",
  "notes": ["KML output: reprojected from EPSG:3857 to EPSG:4326 (KML requires WGS84 longitude/latitude)"]
}
```

From Python, pass a list to collect the same notes:

```python
from geolint.core.io import save_dataset

notes = []
save_dataset(gdf, "out.dxf", notes=notes)
```

## PostGIS

Install the optional extra first:

```bash
pip install "geolint[postgis]"   # sqlalchemy, psycopg2-binary, geoalchemy2
```

Read a table or a query with a `postgresql://` (or `postgres://`) URI:

```bash
geolint validate postgresql://user:pass@host:5432/gis --table public.parcels
geolint info     postgresql://user:pass@host:5432/gis --sql "SELECT * FROM roads WHERE class = 'A'"
geolint fix      postgresql://user:pass@host:5432/gis --table parcels -o parcels.fgb
```

- `--table schema.name` reads a table or view. Without a schema, the
  connection's `search_path` is used. Quote odd names: `--table '"My Schema"."Roads"'`.
- `--sql QUERY` reads any SELECT. The first geometry or geography column in
  the result is used.
- The geometry column of a table is detected from PostGIS `geometry_columns`,
  so tables whose geometry column is called `geom`, `shape`, `wkb_geometry`
  etc. all work. The SRID becomes the CRS.
- `table=` / `sql=` may also be given as URI query parameters
  (`postgresql://host/gis?table=public.parcels`).
- `--max-features N` adds a `LIMIT N` (no cap by default for PostGIS). When
  the cap is hit the report carries a `Feature cap reached` warning.

Write the repaired result back to PostGIS:

```bash
geolint fix input.gpkg -o postgresql://user:pass@host/gis \
    --output-table public.parcels_clean --if-exists replace
```

`--if-exists` is `fail` (default), `replace` or `append`.

### Credentials

Passwords never appear in GeoLint output. URIs and error messages are
redacted (`postgresql://user:***@host/gis`, `password=***`) in text output,
`--json`, `--report` files, SARIF and the `fix` output block. Prefer a
`~/.pgpass` file or `PGPASSWORD` over putting the password on the command
line, since shells keep command history.

## OGC web services

GeoLint passes OGC connection strings to the GDAL WFS and OAPIF drivers:

```bash
geolint validate "WFS:https://example.com/geoserver/wfs" --source-layer topp:states
geolint validate "OAPIF:https://demo.ldproxy.net/daraa" --source-layer AeronauticCrv
geolint info https://example.com/ogcapi/collections/lakes/items
```

- `--source-layer NAME` is the WFS typename or the OGC API collection id. It
  is required when the service publishes more than one layer (the error lists
  the available ones). A WFS typename may be given without its namespace
  prefix (`states` for `topp:states`) when that is unambiguous.
- A plain `http(s)://.../collections/<id>/items` URL is probed; if it answers
  with a GeoJSON FeatureCollection it is read as OGC API Features (following
  paging links). Query parameters other than `limit` and `f` (for example
  `bbox`) are not forwarded and the report says so. Any other URL is read as
  a remote file, as before.
- `--max-features N` caps how many features are downloaded. The default for
  web services is 100000; `--max-features 0` disables the cap. When the cap
  is hit, the report carries a `Feature cap reached` warning.

## Testing the connectors

`tests/core/test_sources.py` and `tests/cli/test_formats_cli.py` exercise
WFS and OGC API Features against a small local `http.server`
(`tests/ogc_test_server.py`), so no external network is needed.

PostGIS integration tests run only when a server is configured:

```bash
GEOLINT_TEST_PG_URI=postgresql://postgres:pw@127.0.0.1:5432/geolint_test \
    python -m pytest tests/core/test_sources.py tests/cli/test_formats_cli.py
```

The database needs the `postgis` extension available (the tests run
`CREATE EXTENSION IF NOT EXISTS postgis` and create a `geolint_test` schema).
A throwaway server works well:

```bash
initdb -D /tmp/pg -U postgres --auth=md5 --pwfile=<(echo pw)
pg_ctl -D /tmp/pg -o "-p 54329 -c listen_addresses=127.0.0.1" -l /tmp/pg.log start
psql -h 127.0.0.1 -p 54329 -U postgres -c "CREATE DATABASE geolint_test"
```

## Limitations

- KML, CSV and DXF are lossy in different ways (see the output table); the
  report always lists what was changed or dropped.
- PostGIS `geography` columns are read when selected via `--sql`; table
  lookup through `--table` uses `geometry_columns` only.
- OGC API Features filters (`bbox`, `datetime`, CQL) are not passed through.
- Web uploads in `geolint web` accept the single-file formats (`.fgb`,
  `.gml`, `.gpx`, `.dxf`, `.kml`, `.kmz`); MapInfo TAB and File Geodatabase
  need their sidecar files, so zip a `.gdb` folder before uploading.
