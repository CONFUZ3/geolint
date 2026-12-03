# GeoLint

**GeoLint is the spatial equivalent of a code linter and auto-formatter for maps.**

A robust, open-source Python toolkit to systematically detect, validate, repair, and standardize geospatial vector datasets with an intuitive web interface.

## Features

### 🔍 **Validation Engine**
- File integrity checks (shapefile bundles, format validation)
- Geometry validity analysis
- Mixed geometry type detection
- Coordinate Reference System (CRS) presence verification

### ✅ **Data Quality Checks**
- **Topology**: duplicate geometries, overlapping polygons, slivers / zero-area geometries, duplicate vertices, coverage gaps, line dangles, self-intersecting lines, pseudo-nodes
- **Attributes**: ID uniqueness, null fields, shapefile-unsafe field names
- **Spec compliance**: GeoJSON winding order, out-of-range coordinates

### 🧩 **Inter-Layer & Coverage Checks**
- Coverage gaps (enclosed slivers/holes between adjacent polygons)
- Line-network topology: dangles, self-intersections, pseudo-nodes
- Cross-layer rules: must-not-overlap and must-be-covered-by between two layers
- Multi-layer GeoPackage support with CRS alignment (`error` or `align` policy)

### 📐 **Spec Conformance Profiles**
- **RFC 7946** (GeoJSON): WGS84 CRS, right-hand winding, coordinate range, supported geometry types, antimeridian
- **GeoPackage**: container validity, `gpkg_contents`/SRS tables, `geometry_type_name`, R-tree index
- **GeoParquet 1.1**: `geo` file metadata, version, primary column, column encodings, CRS PROJJSON
- CI-friendly: `--fail-on-nonconformance` exits non-zero when an error-severity check fails

### ⚙️ **Config-as-Code, Contracts & Severity**
- `geolint.toml` / `.geolint.yml`: per-check **severity** (error/warning/info/off), thresholds, scoping
- **Data contracts**: required columns, dtypes, expected geometry type / CRS / bounds, and per-column rules (not-null, unique, range, enum, regex)
- Severity-driven **exit codes** (`--strict`) and a **baseline file** for incremental adoption on messy data

### 🚦 **CI-Native Distribution**
- **SARIF 2.1.0** output (`--sarif`) → GitHub code-scanning annotations on PRs
- **GeoJSON error layer** (`--error-layer`) → open flagged features straight in QGIS
- A **pre-commit hook** (`geolint-precommit`) and a reusable **GitHub Action** (`action.yml`)

### ☁️ **Cloud-Native Scale**
- Read **remote** inputs directly: `s3://`, `gs://`, `https://` (via GDAL `/vsi` and pyarrow)
- Optional **DuckDB** backend (`info --fast`) for quick count/bbox over large GeoParquet without loading it all

### 🗺️ **CRS Management**
- Automatic CRS detection and inference
- Interactive CRS selection with confidence scoring
- Popular CRS quick-select (WGS84, Web Mercator, UTM zones)
- Bounds preview before/after reprojection

### 🔧 **Auto-Repair**
- Fix invalid geometries using `shapely.make_valid`
- Remove empty geometries
- Explode multipart geometries (optional)
- Normalize polygon winding order to the RFC 7946 right-hand rule
- Remove duplicate geometries and duplicate/collinear vertices
- Reproject to target CRS

### 📏 **Geometry Quality, Precision & Z/M** ([docs](docs/geometry-quality.md))
- Spikes, sharp angles, short segments, tiny parts of multipart features, small holes, self-touching rings
- Excess coordinate precision for the CRS, and Z/M problems (mixed 2D/3D, NaN Z, Z range, M presence)
- Fixes: `--precision GRID`, `--force-2d`, `--remove-spikes`, `--remove-small-holes`, `--remove-tiny-parts`

### 🧭 **CRS Diagnostics & Datum Transformations** ([docs](docs/crs.md))
- Detects swapped lat/lon axis order, unit mismatches (degrees vs metres, US feet vs metres) and data outside the CRS area of use (a wrong `.prj`)
- Lists candidate datum transformations with their accuracy and grid availability (`info --transformations`), and lets you pick one (`fix --transformation N`, `--no-ballpark`)
- Reports compound/vertical CRS, datum ensembles, dynamic CRS and coordinate epochs; `fix --swap-axes` repairs swapped data

### 🪢 **Topology Repair** ([docs](docs/repair.md))
- Snap vertices to each other (`--snap`) or to a reference layer (`--snap-to`)
- Extend undershoots and trim overshoots on line networks (`--fix-dangles`)
- Clean polygon coverages: remove overlaps and fill gaps, assigning each piece to the neighbour with the longest shared edge (`--clean-coverage`)
- Coverage simplification that keeps shared borders shared (`--coverage-simplify`)

### 🔗 **Topology Rules & Networks** ([docs](docs/topology-rules.md))
- Cross-layer rules: must-not-intersect, must-be-inside, boundary-must-be-covered-by, point-covered-by-line, endpoint-covered-by, plus single-layer must-not-self-overlap and must-be-single-part
- Declare rules as code with `[[topology_rules]]` in `geolint.toml`
- Line network analysis (`geolint network`): disconnected subnetworks, flow-direction flips, degree histogram

### 🏷️ **Attribute Rules & Encoding** ([docs](docs/attributes.md))
- Cross-field rules (`when = "type == 'road'"`, `then = "width > 0"`) evaluated by a safe expression parser
- Lookup tables, coded-value domains, date formats and ranges, text length limits
- Mojibake and `.cpg` encoding detection, DBF field length limits, `--encoding` override
- Shapefile exports always write a UTF-8 `.cpg` and report how field names were truncated to 10 characters

### 🔀 **Dataset Comparison & ISO 19157 Quality** ([docs](docs/compare.md))
- `geolint diff OLD NEW`: added, removed and modified features (geometry and attributes), schema and CRS changes, a changes layer for QGIS
- `geolint quality`: completeness (omission/commission) against reference data and positional accuracy (RMSE, NSSDA 95%) against control points
- `geolint edgematch`: features that fail to line up across tile or map-sheet edges

### 🗂️ **Metadata, STAC & Vector Tiles** ([docs](docs/metadata-and-tiles.md))
- Checks ISO 19115/19139, ISO 19115-3 and FGDC CSDGM records, and compares the declared extent, CRS and feature count with the data
- Generates a metadata skeleton from a dataset (`geolint metadata generate`)
- Structural STAC Item/Collection/Catalog validation, offline
- MBTiles and PMTiles v3 archive validation (`geolint tiles`)

### 🛰️ **Raster Support** ([docs](docs/raster.md))
- `geolint raster validate`: CRS and georeferencing, NoData problems, empty/constant bands, Cloud Optimized GeoTIFF layout
- `--consistency` across a set of rasters: CRS, resolution, dtype, band count, NoData and pixel-grid alignment
- `geolint raster fix --to-cog` and `geolint raster info`

### 🔌 **Formats & Data Sources** ([docs](docs/formats.md))
- Write FlatGeobuf, KML, CSV (WKT), File Geodatabase, GML, DXF and MapInfo TAB as well as GeoPackage, GeoJSON, Shapefile and GeoParquet
- Read and write PostGIS (`postgresql://...` with `--table` / `--sql`, `--output-table`); credentials are redacted from all output
- Read WFS and OGC API Features services (`WFS:...`, `OAPIF:...`)

### 🧾 **Review Workflow & Scale** ([docs](docs/workflow.md))
- Per-feature exceptions with a recorded reason and optional expiry (`geolint exceptions add/list/remove/prune`)
- `--workers N` runs the pairwise topology checks and batch jobs on several cores (results identical to serial)
- `--sample N` validates a spatially stratified sample of very large datasets

### 📊 **Batch Processing**
- Multi-file upload and processing
- Unified CRS strategy selection
- Merge multiple datasets into single file
- Aggregate validation reports

### 🌐 **Modern Web Interface**
- Clean, responsive Streamlit UI
- Drag-and-drop file upload
- Real-time validation dashboard
- Interactive charts and maps
- Download cleaned files in multiple formats

## Quick Start

### Installation

Install from PyPI (this puts the `geolint` command on your PATH):

```bash
pip install geolint            # core CLI
pip install "geolint[web]"     # also install the Streamlit web UI
```

Optional extras: `web` (Streamlit UI), `yaml` (YAML config), `duckdb` (DuckDB backend), `cloud` (S3/remote I/O), `raster` (raster checks via rasterio), `postgis` (PostGIS input/output). Combine them, e.g. `pip install "geolint[web,cloud]"`.

To install from source, run from the repo root:

```bash
pip install .          # regular install
pip install -e .       # editable/development install
pip install -e ".[dev]"  # with the test/lint toolchain
```

### Run the Web App

The web UI ships as an optional extra (`pip install "geolint[web]"`), then:

```bash
geolint web
```

Open your browser to `http://localhost:8501`

### Command Line Usage

After installation, the `geolint` command exposes the full toolkit:

#### `geolint validate <input> [--json] [--report PATH]`

Validate only — runs the full check suite and reports problems without modifying any data. Exits non-zero when hard errors are found (warnings alone still exit 0), making it suitable for CI pipelines. Use `--json` for a machine-readable report on stdout and `--report PATH` to write the report to a file.

**Spec conformance:**

- `--profile {rfc7946,geopackage,geoparquet}` — check conformance against a target spec; results appear under the `conformance` key
- `--fail-on-nonconformance` — exit non-zero when an error-severity profile check fails (CI gate)

**Inter-layer & multi-layer** (any of these switches to multi-layer mode; a multi-layer GeoPackage is auto-detected):

- `--layer NAME` — select a GeoPackage layer (repeatable)
- `--against PATH` — additional layer/file for cross-layer checks (repeatable)
- `--must-not-overlap A:B` — assert layer A does not overlap layer B (repeatable)
- `--must-be-covered-by A:B` — assert layer A is fully covered by layer B (repeatable)
- `--coverage-gaps LAYER` / `--coverage-gaps-all` — check layer(s) for coverage gaps
- `--crs-policy {error,align}` — how to handle differing CRS across layers (default `error`)
- `--target-crs EPSG:XXXX` — target CRS for `--crs-policy align`
- `--force` — run checks past the feature-count safety caps

#### `geolint info <input> [--json] [--infer-crs]`

Print CRS information, bounds, and geometry types for a dataset. With `--infer-crs`, GeoLint suggests a likely CRS when none is set. `--json` emits the info as JSON. Use `--list-profiles` (no input needed) to list the available conformance profiles.

#### `geolint fix <input> -o OUTPUT [options]`

Repair, reproject, and export a single file. Options:

- `-f, --format {gpkg,geojson,shp,parquet}` — output format
- `--assign-crs EPSG:XXXX` — set the CRS without reprojecting (use when the data has no CRS)
- `--target-crs EPSG:XXXX` — reproject to the given CRS
- `--no-fix-invalid` — skip invalid-geometry repair
- `--no-remove-empty` — keep empty geometries
- `--remove-duplicates` — drop duplicate geometries
- `--clean-vertices` — remove duplicate/collinear vertices
- `--normalize-winding` — normalize polygon winding to the RFC 7946 right-hand rule
- `--explode-multipart` — split multipart geometries into single parts
- `--simplify TOL` — simplify geometries with the given tolerance
- `--report PATH` — write the operation report to a file
- `--json` — print a machine-readable JSON report

#### `geolint batch <inputs...> -o OUTDIR [options]`

Validate, repair, and reproject many files at once, writing the results to `OUTDIR`. Options:

- `--no-unify-crs` — do not unify the CRS across inputs
- `--target-crs EPSG:XXXX` — target CRS for unification/reprojection
- `--crs-strategy {manual,use_most_common,auto_detect}` — how to choose the unified CRS
- `--no-fix-geometries` — skip geometry repair
- `--merge` — write a single merged file instead of one per input
- `-f, --format {gpkg,geojson,shp,parquet}` — output format
- `--report PATH` — write an aggregate report to a file

#### `geolint web`

Launch the Streamlit web UI.

#### More commands

Each of these has its own page under `docs/` with every flag and check id:

| Command | Purpose |
|---------|---------|
| `geolint diff OLD NEW [--key COL]` | Compare two versions of a dataset |
| `geolint quality DATA --reference REF [--control-points PTS]` | ISO 19157 completeness and positional accuracy |
| `geolint edgematch TILE...` | Edge-matching across adjacent tiles |
| `geolint network LINES` | Line network connectivity and flow direction |
| `geolint exceptions add/list/remove/prune` | Manage per-feature exceptions |
| `geolint metadata check/generate` | ISO 19115, FGDC and STAC metadata |
| `geolint tiles FILE` | MBTiles / PMTiles v3 validation |
| `geolint raster validate/info/fix` | Raster and COG validation and repair |

#### Examples

```bash
# Validate a file in CI (exits non-zero on hard errors)
geolint validate path/to/data.gpkg --json

# Inspect a dataset and suggest a CRS when none is set
geolint info path/to/data.shp.zip --infer-crs

# Repair, reproject, and simplify a single file
geolint fix data.shp.zip -o clean.gpkg --target-crs EPSG:4326 --simplify 0.001

# Assign a CRS to data that has none, then export to GeoJSON
geolint fix points.csv -o points.geojson -f geojson --assign-crs EPSG:4326

# Batch process several files into one merged GeoPackage
geolint batch a.geojson b.gpkg -o out/ --merge -f gpkg

# Check GeoJSON RFC 7946 conformance and fail CI if non-conformant
geolint validate data.geojson --profile rfc7946 --fail-on-nonconformance

# Inter-layer checks across two files
geolint validate parcels.geojson --against roads.geojson \
    --must-not-overlap parcels:roads --json

# Multi-layer GeoPackage: coverage gaps + containment rule
geolint validate city.gpkg --coverage-gaps-all \
    --must-be-covered-by buildings:parcels

# Fix swapped lat/lon, then snap and clean a parcel coverage
geolint fix parcels.gpkg -o clean.gpkg --swap-axes --snap 0.01 --clean-coverage

# Reproject with an explicit datum transformation (pick N from the listing)
geolint info data.gpkg --transformations EPSG:4269
geolint fix data.gpkg -o out.gpkg --target-crs EPSG:4269 --transformation 1 --no-ballpark

# What changed between two deliveries? Fail CI if anything did
geolint diff parcels_v1.gpkg parcels_v2.gpkg --key parcel_id --changes-layer changes.geojson --fail-on-change

# Validate a PostGIS table directly
geolint validate "postgresql://user@host/db" --table public.parcels --strict

# Validate rasters as a consistent, cloud-optimized set
geolint raster validate tiles/*.tif --consistency --require-cog

# List available conformance profiles
geolint info --list-profiles

# Launch the web UI from the CLI
geolint web
```

### Configuration, CI gating & cloud inputs

Declare a `geolint.toml` (or `.geolint.yml`) in your project root to turn GeoLint into a real gate (see `examples/geolint.toml`):

```toml
[severity]                      # error | warning | info | off
overlapping_polygons = "error"
pseudo_nodes = "off"

[thresholds]
gap_area_tol = 0.0

[contract]                      # data contract: what the dataset must look like
required_columns = ["id", "name"]
geometry_type = "Polygon"
crs = "EPSG:4326"

[[contract.columns]]
name = "id"
not_null = true
unique = true
```

```bash
# Gate CI on a config (error-severity findings -> exit 1); treat warnings as errors with --strict
geolint validate parcels.gpkg --config geolint.toml
geolint validate parcels.gpkg --strict

# Adopt incrementally on messy data: snapshot current findings, then suppress them
geolint validate parcels.gpkg --strict --write-baseline .geolint-baseline.json
geolint validate parcels.gpkg --strict --baseline .geolint-baseline.json

# Emit SARIF for GitHub code scanning, and a GeoJSON layer of the offending features
geolint validate parcels.gpkg --strict --sarif geolint.sarif --error-layer errors.geojson

# Read remote data, or get a fast count/bbox of huge GeoParquet via DuckDB
geolint validate s3://bucket/parcels.parquet --profile geoparquet
geolint info s3://bucket/huge.parquet --fast
```

GeoLint ships a **pre-commit hook** (`.pre-commit-hooks.yaml`) and a reusable **GitHub Action** (`action.yml`); see `examples/github-workflow.yml` for a ready-to-copy workflow that uploads SARIF.

```yaml
# .pre-commit-config.yaml
- repo: https://github.com/CONFUZ3/geolint
  rev: v0.3.0
  hooks:
    - id: geolint
      args: [--strict]
```

## Interactive Mode

For exploratory work, GeoLint ships an interactive REPL and a guided wizard so you can load a dataset once and iterate on it without re-running the CLI.

### REPL Shell

```bash
geolint            # no args -> opens the REPL
geolint shell      # same thing, explicitly
geolint shell data.gpkg   # preload a file on startup
```

Both forms open a persistent shell with a `geolint>` prompt. Command history and tab-completion are available. The following commands are supported inside the shell:

- `load <path>` — load a dataset into the session
- `info` — print CRS, bounds, and geometry types
- `check` (alias `validate`) — run the full validation suite
- `infer-crs` — suggest a likely CRS when none is set
- `assign-crs <crs>` — set the CRS without reprojecting (e.g. `assign-crs EPSG:4326`)
- `reproject <crs>` — reproject the loaded dataset to the given CRS
- `fix [--no-fix-invalid] [--no-remove-empty] [--remove-duplicates] [--clean-vertices] [--normalize-winding] [--explode-multipart] [--simplify TOL]` — repair geometries in place
- `save <path> [--format FMT]` — export the current dataset
- `reset` — discard changes and restore the originally loaded dataset
- `status` — show what is currently loaded and any pending changes
- `health` — quick health summary of the current dataset
- `/help` — list available commands
- `/quit` — exit the shell

The REPL is also scriptable — pipe a list of commands to it:

```bash
printf 'load x.gpkg\ncheck\nquit\n' | geolint shell
```

### Guided Wizard

```bash
geolint wizard           # start the wizard
geolint wizard data.gpkg # preload a file
```

The wizard walks you through a step-by-step flow: load a file -> validate it -> choose a CRS -> choose which fixes to apply -> export the result.

## Supported Formats

- **Input**: Shapefile (.zip/.shp), GeoPackage (.gpkg), GeoJSON (.geojson), KML/KMZ, CSV with lat/lon or WKT columns (.csv), GeoParquet (.parquet), FlatGeobuf (.fgb), GML, GPX, DXF, MapInfo TAB, File Geodatabase (.gdb), PostGIS, WFS, OGC API Features
- **Output**: GeoPackage, GeoJSON, Shapefile (.zip), GeoParquet, FlatGeobuf, KML, CSV (WKT), File Geodatabase, GML, DXF, MapInfo TAB, PostGIS
- **Raster** (`raster` extra): GeoTIFF, Cloud Optimized GeoTIFF and other GDAL raster formats
- **Metadata & tiles**: ISO 19139 / 19115-3 XML, FGDC CSDGM XML, STAC JSON, MBTiles, PMTiles v3

Run `geolint info --list-formats` to see what your installation supports.

## Usage

### Single File Mode
1. Upload a geospatial file
2. Review validation results and CRS information
3. Select target CRS and fix options
4. Click "AutoFix" to process
5. Download cleaned file and report

### Batch Processing Mode
1. Upload multiple files
2. Choose unified CRS strategy
3. Run batch validation and operations
4. Download all cleaned files or merged dataset

## Architecture

```
geolint/
├── geolint/
│   ├── core/           # Core validation and processing engine
│   │   ├── validation.py
│   │   ├── checks.py    # Topology, attribute & spec quality checks
│   │   ├── crs.py
│   │   ├── geometry.py
│   │   ├── transform.py
│   │   ├── batch.py
│   │   ├── report.py
│   │   ├── geom_quality.py   # Geometry quality, precision, Z/M
│   │   ├── crs_checks.py     # Axis order, units, extent, transformations
│   │   ├── repair.py         # Snapping and coverage repair
│   │   ├── topology_rules.py # Cross-layer topology rules
│   │   ├── network.py        # Line network analysis
│   │   ├── attributes.py     # Expression rules, domains, encoding
│   │   ├── diff.py / quality.py / edgematch.py
│   │   ├── metadata.py / stac.py / tiles.py
│   │   ├── sources.py        # PostGIS and OGC services
│   │   └── exceptions.py / parallel.py / sampling.py
│   ├── raster/         # Raster checks, COG validation and fixes
│   ├── cli/            # Command-line interface
│   │   └── main.py
│   └── web/            # Streamlit web interface
│       ├── app.py
│       ├── components.py
│       └── styles.css
├── docs/               # Per-feature documentation
├── tests/              # Comprehensive test suite
└── requirements.txt
```

## Development

### Running Tests

```bash
pytest
```

### Code Formatting

```bash
black geolint/
isort geolint/
```

