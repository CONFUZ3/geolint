# Comparing datasets

GeoLint has three commands that compare a dataset with something else:

| Command | Compares | Answers |
|---------|----------|---------|
| `geolint diff OLD NEW` | two versions of one dataset | What was added, removed or edited? Did the schema or CRS change? |
| `geolint quality DATASET --reference REF --control-points PTS` | a dataset with reference data | How complete is it? How accurate are its positions (RMSE, NSSDA)? |
| `geolint edgematch TILE TILE ...` | neighbouring tiles / map sheets | Do features line up across sheet edges? |

All three accept the same inputs as `geolint validate` (GeoPackage, GeoJSON,
zipped Shapefile, GeoParquet, CSV, KML, remote URLs) and support `--json` and
`--report PATH`.

## Exit codes

| Code | Meaning |
|------|---------|
| 0 | The comparison ran. Differences alone do not fail the command. |
| 1 | A gate you asked for was hit: `diff --fail-on-change` found a change, or `edgematch --fail-on-mismatch` found a mismatch. |
| 2 | An input could not be read, a requested column is missing, or the comparison could not run. |

Code 2 for errors keeps "something changed" (1) and "something broke" (2)
apart, as in GNU `diff`. Error messages go to stderr. With `--json`, stdout
holds only the JSON document; status lines such as "Report written to ..." go
to stderr.

## `geolint diff`

```bash
geolint diff roads_2024.gpkg roads_2025.gpkg --key road_id
geolint diff old.geojson new.geojson --geom-tolerance 0.01 --changes-layer changes.gpkg
geolint diff old.gpkg new.gpkg --key id --ignore-columns updated_at,editor --fail-on-change
```

| Flag | Meaning |
|------|---------|
| `--key COL` | Pair features by this column. Without it, features are paired by geometry. |
| `--geom-tolerance T` | Geometry differences up to this Hausdorff distance (in OLD's CRS units) are ignored. Also the search distance for tolerant geometry matching. Default 0. |
| `--ignore-columns a,b` | Leave these columns out of attribute and schema comparison. |
| `--changes-layer PATH` | Write changed features to `.gpkg` or `.geojson` for review in QGIS. |
| `--json` | Print the JSON report. |
| `--report PATH` | Save the JSON report. |
| `--fail-on-change` | Exit 1 when any feature, schema or CRS change exists. |

### How features are matched

**With `--key`**, each feature is paired with the feature that has the same key
value. Rows whose key is null, or whose key value occurs more than once on
either side, cannot be paired by key. They are listed under `key_issues` (counts
and sample keys) and then matched among themselves by geometry, as described
next. Numeric and text keys (for example `1` and `"1"`) are compared as text
with a warning.

**Without a key**, features are matched in two passes:

1. Exact geometry: geometries are normalized (ring start, ring direction and
   part order do not matter) and compared as WKB. Duplicate geometries are
   paired one-to-one, preferring pairs whose attributes are also identical.
2. Within tolerance (only when `--geom-tolerance` > 0): remaining features are
   paired when their Hausdorff distance is at most the tolerance, closest
   pairs first, one-to-one. Candidates come from an STRtree search, so large
   datasets stay fast.

Anything left unmatched is **removed** (only in OLD) or **added** (only in NEW).
Matched pairs are **unchanged** or **modified**. A modification is `geometry`,
`attributes` or `both`. For attribute changes, the report lists which columns
changed, with old and new values for a sample of features, and a per-column
count of changed values. Geometry changes include the Hausdorff distance as
`geometry_shift`.

Geometry comparison is strict by default: two geometries with the same shape
but different vertices (for example an extra collinear vertex) count as
changed. Set `--geom-tolerance` to ignore differences below a distance.

### Schema and CRS

- `schema.added` / `schema.removed`: columns present on one side only.
- `schema.type_changed`: the type family changed (integer, float, text,
  boolean, datetime), for example integer to text.
- `schema.storage_changed`: same family, different storage (`int32` to
  `int64`, `object` to `str`). This is common after converting between
  formats and is informational: it does not count as a change.
- If both datasets have a CRS and they differ, NEW is reprojected to OLD's CRS
  before comparing and the report says so (`crs.reprojected`, `crs.note`). A
  CRS change counts as a change for `--fail-on-change`.
- If only one side has a CRS, coordinates are compared as-is with a warning.

### Changes layer

`--changes-layer changes.gpkg` (or `.geojson`) writes one feature per change
with these columns, followed by the feature's attributes:

| Column | Content |
|--------|---------|
| `change_type` | `added`, `removed` or `modified` |
| `change_detail` | `geometry`, `attributes` or `both` (modified rows) |
| `changed_columns` | comma-separated changed columns |
| `old_index`, `new_index` | row positions in OLD and NEW |

Added and modified rows carry NEW's geometry and attributes; removed rows carry
OLD's. If the data already has a column with one of these names, the data
column is renamed with a `_1` suffix. An empty layer is written when nothing
changed.

### JSON report (abridged)

```json
{
  "old": {"feature_count": 3, "crs": "EPSG:4326", "columns": 2, "path": "old.gpkg"},
  "new": {"feature_count": 3, "crs": "EPSG:4326", "columns": 2, "path": "new.gpkg"},
  "feature_count_delta": 0,
  "crs": {"old": "EPSG:4326", "new": "EPSG:4326", "changed": false, "reprojected": false},
  "schema": {"added": [], "removed": [], "type_changed": [], "storage_changed": [], "changed": false},
  "matching": {"method": "key", "key": "id", "matched_by_key": 2, "matched_total": 2},
  "summary": {"added": 1, "removed": 1, "modified": 1, "unchanged": 1,
              "geometry_changed": 0, "attributes_changed": 1, "both_changed": 0},
  "column_change_counts": {"name": 1},
  "samples": {"modified": [{"key": 2, "change": "attributes",
                            "changed_columns": {"name": {"old": "b", "new": "B"}}}]},
  "key_issues": {"null_keys": {"old": 0, "new": 0}, "duplicate_keys": {"...": "..."}},
  "has_changes": true
}
```

Indices in the report are row positions (0-based) in each input.

## `geolint quality`

```bash
geolint quality survey.gpkg --reference authoritative.gpkg --key parcel_id
geolint quality survey.gpkg --reference authoritative.gpkg --match-tolerance 2
geolint quality survey.gpkg --control-points gnss_checkpoints.gpkg --match-tolerance 5
```

| Flag | Meaning |
|------|---------|
| `--reference REF` | Reference dataset for completeness. |
| `--control-points PTS` | Point layer of true positions for positional accuracy. |
| `--key COL` | Pair dataset and reference features by this column (completeness). |
| `--control-key COL` | Pair control points with dataset features by this column. Default: nearest point or vertex. |
| `--match-tolerance T` | Maximum match distance in metres. Completeness default 0 (geometries must coincide); control points default unlimited. |
| `--json`, `--report PATH` | JSON output. |

At least one of `--reference` and `--control-points` is required.

### Units and CRS

Distances are reported in metres. If the data uses a geographic CRS (degrees)
or a projected CRS with other units, everything is reprojected to the local
UTM zone (estimated from the data extent) and the report notes it under
`crs.notes`. When inputs use different CRSs they are aligned first. Inputs
without any CRS are assumed to be in metres, with a note.

### Completeness (ISO 19157 7.3.1)

- **Omission**: reference features with no counterpart in the dataset.
- **Commission**: dataset features with no counterpart in the reference
  (excess items, including surplus duplicates).

Pairing is one-to-one. With `--key`, the k-th occurrence of a key in the
reference pairs with the k-th occurrence in the dataset, so a key that appears
twice in the dataset and once in the reference gives one excess item. Null keys
never match. Without a key, features are paired when their Hausdorff distance
is within `--match-tolerance`, closest pairs first.

Rates follow ISO 19157 ("rate of missing items", "rate of excess items"): both
are divided by the number of reference features. `completeness_rate` is
matched / reference count.

### Positional accuracy (ISO 19157 7.3.4, NSSDA)

Each control point is paired with the nearest dataset point, or nearest vertex
of a line or polygon, within `--match-tolerance` (or with the nearest vertex of
the feature sharing its `--control-key`). Errors are dataset position minus
control position. The report gives:

| Value | Formula |
|-------|---------|
| `rmse_x`, `rmse_y` | sqrt(mean(dx^2)), sqrt(mean(dy^2)) |
| `rmse_r` | sqrt(RMSE_x^2 + RMSE_y^2) |
| `nssda.accuracy_95` | NSSDA horizontal accuracy at 95% confidence |
| `max_error`, `mean_error` | largest and mean radial error |
| `mean_dx`, `mean_dy` | mean offsets (a large value suggests a systematic shift) |
| `matched_count`, `unmatched_reasons` | how many control points were used and why others were not |

NSSDA (FGDC-STD-007.3-1998):

- When RMSE_x and RMSE_y are equal (within 1%): Accuracy_r = 1.7308 x RMSE_r.
- Otherwise: Accuracy_r = 2.4477 x 0.5 x (RMSE_x + RMSE_y). This
  approximation is valid when RMSE_min / RMSE_max is between 0.6 and 1.0;
  outside that range the value is still reported, with
  `approximation_valid: false` and a note.

Example: errors of (3, 4), (-3, -4), (3, -4) and (-3, 4) metres give
RMSE_x = 3, RMSE_y = 4, RMSE_r = 5 and NSSDA accuracy 8.567 m. NSSDA
recommends at least 20 control points; the report notes when fewer are used.

## `geolint edgematch`

```bash
geolint edgematch sheet_A1.gpkg sheet_A2.gpkg sheet_B1.gpkg sheet_B2.gpkg --tolerance 0.05
geolint edgematch sheets.gpkg --tolerance 0.05 --key-columns road_class,name --error-layer edge_errors.gpkg
```

A single GeoPackage argument is read as one tile per layer.

| Flag | Meaning |
|------|---------|
| `--tolerance T` | Maximum distance between an edge point and its counterpart, in CRS units. Also the slack used to decide which points lie on the edge and which tiles touch. Default 0. |
| `--key-columns a,b` | Attributes that must agree across the edge. |
| `--error-layer PATH` | Write mismatch locations as points (`.gpkg` or `.geojson`). |
| `--fail-on-mismatch` | Exit 1 when any mismatch is found. |
| `--json`, `--report PATH` | JSON output. |

How it works:

1. Each tile's extent is the bounding box of its features. Two tiles are
   adjacent when one box's east (or north) side lies within the tolerance of
   the other's west (or south) side and the boxes overlap along that side.
   Tiles that only meet at a corner are not paired.
2. On each shared edge, GeoLint collects **edge points**: line endpoints
   (every part of a multi-line) and polygon boundary vertices lying on the edge.
   A tile's edge points are checked only where the neighbour's extent covers
   them.
3. Each edge point must have a counterpart edge point in the neighbour within
   the tolerance, otherwise it is a `missing_counterpart`. Both directions are
   checked, so a misaligned line shows up once on each side.
4. With `--key-columns`, a matched point passes if at least one counterpart
   within the tolerance has equal values in every key column. Otherwise it is
   an `attribute_mismatch`, reported with both sets of values.

Tiles in different CRSs are reprojected to the first tile's CRS. With a
geographic CRS the tolerance is in degrees (the report warns).

Each mismatch in the JSON report has its tile, neighbour, feature index, point
kind, `x`/`y` location and the distance to the nearest counterpart. The JSON
lists up to 1000 mismatches (`mismatches_truncated` says when more exist); the
error layer always contains all of them.

## Python API

```python
from geolint.core.diff import diff_datasets, write_vector_layer
from geolint.core.quality import completeness, positional_accuracy, quality_report
from geolint.core.edgematch import edgematch_tiles

result = diff_datasets(old_gdf, new_gdf, key="id", geom_tolerance=0.01)
result.report            # JSON-ready dict
result.changes_layer()   # GeoDataFrame with change_type

qa = positional_accuracy(dataset_gdf, control_gdf, match_tolerance=5)
qa["rmse_r"], qa["nssda"]["accuracy_95"]

report, error_points = edgematch_tiles({"A1": gdf_a1, "A2": gdf_a2}, tolerance=0.05)
```

## Limitations

- `diff` compares one layer per input file; pick the layer you want by
  exporting it first if the file has several.
- Tile extents in `edgematch` come from the data, not from a sheet index. A
  tile whose features stop short of the true sheet edge is not detected as
  adjacent, and a tile whose features form a single straight line along the
  edge has a zero-width extent and is skipped.
- Only line endpoints and polygon vertices are checked across edges. Points
  and lines that run along an edge are not examined.
- Positional accuracy is horizontal only (no vertical RMSE_z).
- These commands produce their own reports and do not feed `validate`'s
  findings, SARIF or baseline.
