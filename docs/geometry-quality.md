# Geometry quality, precision and Z/M checks

GeoLint inspects the inside of every geometry (vertices, segments, parts, rings
and coordinate values) in addition to the topology, attribute and coordinate
checks. Results appear in the validation report under
`checks.geometry_quality.<check_id>` and as severity-tagged findings, so they
drive exit codes, SARIF output, baselines and the `--error-layer` export.

Every check returns at least:

| key | meaning |
| --- | --- |
| `count` | number of affected features (rows) |
| `sample_indices` | 0-based row positions of affected features (at most 50) |
| `message` | one-line summary used as the finding message |

The implementation lives in `geolint/core/geom_quality.py` and is vectorized
with `shapely.get_coordinates` and numpy (about 5 seconds for 200,000 polygons
with 3.4 million vertices).

## Checks

| check id | default severity | what it flags |
| --- | --- | --- |
| `spikes` | warning | needle vertices on polygon rings and lines |
| `sharp_angles` | info | vertices with a very acute angle (spikes excluded) |
| `short_segments` | info | non-zero segments shorter than a tolerance |
| `tiny_parts` | warning | negligible parts of multipart features |
| `small_holes` | info | polygon holes below an area |
| `self_touching_rings` | warning | rings that touch themselves, holes touching the shell |
| `excess_precision` | info | more coordinate decimals than the CRS warrants |
| `z_values` | warning | mixed 2D/3D, NaN Z, Z out of range; plus info notes for all-zero Z and M values |

### spikes

A vertex is a spike when both conditions hold:

1. the angle between its two edges is below `spike_angle_deg` (default `1.0`), and
2. its shorter edge (the spike arm) is at least `spike_length_ratio` (default
   `1.0`) times the distance between its two neighbouring vertices (the spike
   base).

The second condition keeps the check focused on needles that go out and come
back. A line that simply overshoots and backtracks a short way has a small angle
but a short return arm; it is reported by `sharp_angles` instead. Both outward
spikes and inward cracks (notches) are detected, on shells, holes and lines.
Consecutive duplicate vertices are ignored when computing angles, so they never
cause false positives. Extra keys: `vertex_count`, `samples` (up to 20 records
with `feature_index`, `x`, `y`, `angle_deg`).

### sharp_angles

Vertices whose edge angle is below `sharp_angle_deg` (default `10.0`) and that
are not spikes. Line end points have no angle and are never flagged. Extra keys:
`vertex_count`, `samples`.

### short_segments

Segments with `0 < length < min_segment_length`. Zero-length segments are left
to the existing `duplicate_vertices` check. When `min_segment_length` is not set
it is derived from the CRS:

| CRS kind | auto tolerance |
| --- | --- |
| geographic | `1e-7` degrees (about 1 cm) |
| projected | `0.001` CRS units (1 mm for metres) |

Without a CRS the layer is assumed geographic when its extent fits inside
+/-180, +/-90 and projected otherwise; the result's `crs_kind` then reads
`assumed_geographic` or `assumed_projected`. Extra keys: `segment_count`,
`min_observed_length`.

### tiny_parts

For features with two or more polygon parts (or two or more line parts), a part
is tiny when its area (polygons) or length (lines) is:

- below `min_part_area` / `min_part_length` (default `0`, disabled), or
- below `min_part_ratio` (default `0.001`, that is 0.1%) of the largest part of
  the same feature.

Single-part features are never flagged. Extra key: `part_count`.

### small_holes

Interior rings with area below `min_hole_area`. When unset the tolerance is
`1e-10` square degrees for geographic data and `1.0` square CRS unit (1 m²) for
projected data. Extra key: `hole_count`.

### self_touching_rings

A feature is flagged (once) when any of these holds:

- a polygon ring repeats a non-consecutive vertex (a ring pinched at a point,
  typical of ESRI-style inverted rings);
- shapely reports the polygon invalid with a `Ring Self-intersection` reason;
- an interior ring touches the exterior ring of its polygon (valid under OGC,
  but often unwanted downstream).

Extra keys: `ring_self_touch`, `hole_touches_shell`,
`ring_self_intersection_invalid` (feature counts per signal).

### excess_precision

Counts the meaningful decimal places of every X and Y value and flags features
with more than:

| CRS kind | threshold key | default |
| --- | --- | --- |
| geographic | `max_decimals_geographic` | `7` (about 1 cm) |
| projected | `max_decimals_projected` | `4` (0.1 mm for metres) |

A value has `d` decimals when rounding it to `d` places reproduces it within a
few units in the last place. Reprojected data typically reports 9 or more
decimals. Extra keys: `max_observed_decimals`, `coordinate_count`,
`max_decimals`, `crs_kind`.

### z_values

`count` and `sample_indices` cover:

- mixed 2D and 3D features (the smaller group is flagged);
- NaN Z values;
- Z values outside `z_min` / `z_max` (only when one of them is set).

Two further conditions produce separate `info` findings (fingerprints
`z_values.all_zero` and `z_values.m_present`) whenever `z_values` is not `off`:

- every Z value is exactly 0, which usually means 3D storage without real
  heights;
- M (measure) values are present, either on the geometries themselves (for
  example GeoParquet read through shapely 2.1+) or declared by the source file.
  pyogrio drops M on read and only says so in a warning, so GeoLint asks pyogrio
  for the layer's declared geometry type (for example `Measured LineString`)
  and records it in `source_geometry_type`. This works for local files
  GDAL can open (GeoPackage, Shapefile, zipped Shapefile and similar).

Extra keys: `features_2d`, `features_3d`, `mixed_dimensions`, `nan_z_count`,
`out_of_range_count`, `z_min_observed`, `z_max_observed`, `all_zero_z`,
`m_present`, `m_source`, `source_geometry_type`.

## Configuration

Severities use the check ids above; thresholds go under `[thresholds]`:

```toml
[severity]
spikes = "error"
excess_precision = "off"

[thresholds]
spike_angle_deg = 1.0
spike_length_ratio = 1.0
sharp_angle_deg = 10.0
min_segment_length = 0.001     # omit for the CRS-based default
min_part_area = 0.0
min_part_length = 0.0
min_part_ratio = 0.001
min_hole_area = 1.0            # omit for the CRS-based default
max_decimals_geographic = 7
max_decimals_projected = 4
z_min = -500
z_max = 9000
```

From Python, pass overrides to `run_checks(gdf, geometry_quality={...})` or call
the individual `check_*` functions in `geolint.core.geom_quality`.

## Repairs with `geolint fix`

| flag | effect |
| --- | --- |
| `--remove-spikes` | removes spike vertices (same definition and thresholds as the `spikes` check; repeated until none remain) |
| `--remove-small-holes AREA` | drops interior rings with area below `AREA` (CRS units squared) |
| `--remove-tiny-parts AREA` | drops polygon parts below `AREA` from multipart features; the largest part is always kept, line parts are untouched |
| `--force-2d` | drops Z and M values |
| `--precision GRID` | snaps coordinates to a grid of size `GRID` with `shapely.set_precision`, then runs `make_valid` on any invalid result |

They run after the standard repair pipeline, in the order shown above, and each
adds an entry to `geometry_processing.operations` in the JSON report (for
example `{"operation": "precision", "grid_size": 0.01, "geometries_changed": 12,
"geometries_collapsed": 1}`). Features that become empty (for example polygons
thinner than the precision grid) are removed unless `--no-remove-empty` is
given, and the removal is reported as a `remove_collapsed` operation.

```bash
geolint fix parcels.gpkg -o parcels_clean.gpkg \
  --remove-spikes --remove-small-holes 1 --remove-tiny-parts 0.5 \
  --force-2d --precision 0.001
```

## Limitations

- Angles and lengths are planar, computed in the layer's CRS units. For
  geographic data the defaults are expressed in degrees.
- `--remove-spikes` rewrites only the rings that contain spikes; consecutive
  duplicate vertices in those rings are dropped too. It does not preserve M.
- `--remove-tiny-parts` interprets its value as an area and only applies to
  polygon parts; use the `tiny_parts` check with `min_part_length` to find
  short line parts.
- M detection from file metadata reads the first layer of the file. Remote
  inputs (s3://, http://) are not inspected for M.
