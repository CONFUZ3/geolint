# GeoLint

[![PyPI](https://img.shields.io/pypi/v/geolint)](https://pypi.org/project/geolint/)
[![Python](https://img.shields.io/pypi/pyversions/geolint)](https://pypi.org/project/geolint/)
[![License](https://img.shields.io/github/license/CONFUZ3/geolint)](LICENSE)
[![Downloads](https://static.pepy.tech/badge/geolint/month)](https://pepy.tech/project/geolint)

A linter and auto-fixer for geospatial data. Point it at a file, get a list of problems, fix what can be fixed, and gate CI on the rest.

```bash
pip install geolint
geolint validate parcels.gpkg
geolint fix parcels.gpkg -o clean.gpkg --target-crs EPSG:4326
```

## What it checks

| Area | Examples |
|------|----------|
| Geometry | invalid, empty, mixed types, spikes, slivers, tiny parts, excess precision, Z/M issues |
| Topology | overlaps, duplicates, coverage gaps, dangles, pseudo-nodes, cross-layer rules |
| CRS | missing CRS, swapped lat/lon, wrong units, data outside the CRS area of use |
| Attributes | unique IDs, nulls, domains, cross-field rules, encoding and mojibake |
| Spec conformance | RFC 7946 GeoJSON, GeoPackage, GeoParquet 1.1 |
| Other | rasters and COGs, ISO 19115 / FGDC / STAC metadata, MBTiles, PMTiles |

Every check can be set to `error`, `warning`, `info` or `off`.

## Install

```bash
pip install geolint
```

Optional extras: `web`, `raster`, `postgis`, `cloud`, `duckdb`, `yaml`. For example `pip install "geolint[web,raster]"`.

## Usage

```bash
# Validate (non-zero exit on errors)
geolint validate data.geojson --profile rfc7946 --json

# Inspect CRS, bounds and geometry types; guess a missing CRS
geolint info data.shp.zip --infer-crs

# Repair and reproject
geolint fix data.gpkg -o out.gpkg --target-crs EPSG:3857 --remove-duplicates

# Cross-layer rules
geolint validate parcels.gpkg --against roads.gpkg --must-not-overlap parcels:roads

# Many files at once, merged into one output
geolint batch a.geojson b.gpkg -o out/ --merge

# What changed between two versions
geolint diff v1.gpkg v2.gpkg --key parcel_id

# Rasters
geolint raster validate tiles/*.tif --consistency --require-cog
```

Other commands: `quality`, `edgematch`, `network`, `exceptions`, `metadata`, `tiles`. Run `geolint <command> --help` for flags.

### Interactive

```bash
geolint shell data.gpkg   # REPL: load, check, fix, reproject, save
geolint wizard            # step-by-step guided flow
geolint web               # Streamlit UI (needs the web extra)
```

## Formats

**Read:** Shapefile, GeoPackage, GeoJSON, GeoParquet, FlatGeobuf, KML/KMZ, CSV (lat/lon or WKT), GML, GPX, DXF, MapInfo TAB, File Geodatabase, PostGIS, WFS, OGC API Features. Remote paths (`s3://`, `gs://`, `https://`) work too.

**Write:** Shapefile, GeoPackage, GeoJSON, GeoParquet, FlatGeobuf, KML, CSV (WKT), GML, DXF, MapInfo TAB, File Geodatabase, PostGIS.

Run `geolint info --list-formats` to see what your install supports.

## Configuration

Drop a `geolint.toml` in your project root:

```toml
[severity]
overlapping_polygons = "error"
pseudo_nodes = "off"

[contract]
required_columns = ["id", "name"]
geometry_type = "Polygon"
crs = "EPSG:4326"

[[contract.columns]]
name = "id"
not_null = true
unique = true
```

Full example in [`examples/geolint.toml`](examples/geolint.toml).

Adopting on messy data? Snapshot existing findings once, then only fail on new ones:

```bash
geolint validate data.gpkg --strict --write-baseline .geolint-baseline.json
geolint validate data.gpkg --strict --baseline .geolint-baseline.json
```

## CI

**GitHub Action**, with SARIF uploaded to code scanning:

```yaml
- uses: CONFUZ3/geolint@v0.3.0
  with:
    path: data/parcels.gpkg
    profile: geopackage
    strict: true
- uses: github/codeql-action/upload-sarif@v3
  if: always()
  with:
    sarif_file: geolint.sarif
```

A full workflow is in [`examples/github-workflow.yml`](examples/github-workflow.yml).

**pre-commit:**

```yaml
- repo: https://github.com/CONFUZ3/geolint
  rev: v0.3.0
  hooks:
    - id: geolint
      args: [--strict]
```

`--error-layer errors.geojson` writes the offending features to a layer you can open in QGIS.

## Docs

- [Geometry quality](docs/geometry-quality.md)
- [CRS diagnostics and transformations](docs/crs.md)
- [Topology repair](docs/repair.md)
- [Topology rules and networks](docs/topology-rules.md)
- [Attributes and encoding](docs/attributes.md)
- [Diff, quality and edge matching](docs/compare.md)
- [Metadata, STAC and tiles](docs/metadata-and-tiles.md)
- [Raster](docs/raster.md)
- [Formats and data sources](docs/formats.md)
- [Exceptions, parallelism and sampling](docs/workflow.md)

## Development

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT
