# Topology repair

`geolint fix` can repair topology problems that the validation checks report:
jittered shared borders, slivers and overlaps between polygons, gaps in a
coverage, and undershooting or overshooting line ends. The operations live in
`geolint.core.repair` and can also be used from Python.

## Command line

```bash
# Snap vertices that are closer than 0.01 CRS units to a shared position
geolint fix parcels.gpkg -o parcels_fixed.gpkg --snap 0.01

# Snap to a reference layer (same CRS required)
geolint fix parcels.gpkg -o out.gpkg --snap-to admin.gpkg --snap-to-tolerance 0.5

# Extend undershoots and trim overshoots of up to 2 m in a road network
geolint fix roads.gpkg -o roads_fixed.gpkg --fix-dangles 2

# Remove overlaps and fill enclosed gaps of up to 10 square units
geolint fix zones.gpkg -o zones_clean.gpkg --clean-coverage --max-gap-area 10

# Simplify a coverage without opening gaps between neighbours
geolint fix zones.gpkg -o zones_simple.gpkg --clean-coverage --coverage-simplify 5
```

| Flag | Meaning |
| --- | --- |
| `--snap TOL` | Snap the vertices of all features to each other within `TOL`. |
| `--snap-to PATH` | Snap vertices and edges to a reference layer. Needs `--snap-to-tolerance`. |
| `--snap-to-tolerance TOL` | Snap distance for `--snap-to`. Only valid together with `--snap-to`. |
| `--fix-dangles TOL` | Line layers: extend undershoots and trim overshoots up to `TOL`. |
| `--clean-coverage` | Polygon layers: remove overlaps and fill enclosed gaps. |
| `--max-gap-area A` | With `--clean-coverage`, only fill gaps whose area is at most `A`. |
| `--coverage-simplify TOL` | Polygon coverages: topology-preserving simplification. |

All tolerances and areas are in the units of the layer's CRS. For a
geographic CRS (EPSG:4326) that means degrees, so reproject with
`--target-crs` first when you want to work in metres.

The repairs run after the standard geometry pipeline (`--fix-invalid`,
`--remove-empty`, `--simplify` and so on) and always in this order:

1. `--snap-to`
2. `--snap`
3. `--fix-dangles`
4. `--clean-coverage`
5. `--coverage-simplify`

Each repair adds an entry to `geometry_processing.operations` in the JSON
report (`--json` or `--report`) with an `operation` name (`snap_to_layer`,
`snap_vertices`, `fix_dangles`, `clean_coverage`, `coverage_simplify`) and its
counts. `final_count` reflects features dropped by `--clean-coverage`.

Inconsistent flags (`--snap-to` without a tolerance, `--max-gap-area` without
`--clean-coverage`, a missing reference file) exit with code 1 before any work
is done. A reference layer whose CRS differs from the input also exits with
code 1 and a message naming both CRSs.

## Operations

### Snap vertices (`--snap`, `snap_vertices(gdf, tolerance)`)

1. Every vertex in the layer is clustered with the vertices within `tolerance`.
   Vertices are visited in coordinate order, so the result does not depend on
   the order of the features. Each cluster collapses onto one existing vertex
   (the lowest x, then lowest y).
2. Vertices of neighbouring features that lie within `tolerance` of a segment
   are inserted into that segment. This turns T-junctions into shared nodes,
   which `shapely.coverage_is_valid` requires.
3. Repeated vertices are removed and any geometry made invalid by snapping is
   repaired with `make_valid` (keeping its dimension). Features that collapse
   completely (smaller than the tolerance) become empty and are counted in
   `geometries_emptied`.

Report: `features_changed`, `vertices_moved`, `vertices_inserted`,
`geometries_repaired`, `geometries_emptied`.

Choose a tolerance that is larger than the digitizing noise and smaller than
the smallest real detail. Clusters are anchored on a seed vertex, so a vertex
never moves by more than `tolerance`.

### Snap to a reference layer (`--snap-to`, `snap_to_layer(gdf, reference_gdf, tolerance, snap_edges=True)`)

Vertices within `tolerance` of a reference vertex move onto the nearest one.
With `snap_edges=True` (always on from the CLI), remaining vertices within
`tolerance` of a reference line or polygon boundary move onto it, and
reference vertices within `tolerance` of a segment are inserted into it, so
borders shared with the reference match exactly. The reference layer is read
only. Both layers must have the same CRS (or both none); otherwise a
`RepairError` is raised.

Report: `features_changed`, `vertices_snapped_to_vertices`,
`vertices_snapped_to_edges`, `vertices_inserted`, `geometries_repaired`.

### Fix dangles (`--fix-dangles`, `fix_dangles(gdf, tolerance)`)

For LineString and MultiLineString features, a dangling end is an endpoint
that touches no other line.

- **Overshoot**: the line crosses another line and continues for at most
  `tolerance` before ending. The tail is trimmed at the crossing.
- **Undershoot**: extending the last segment in its own direction by up to
  `tolerance` hits another line. The end is moved to the first hit.

The junction point is also inserted as a vertex into the line that was hit,
so both lines share an exact coordinate. Two dangles that face each other are
joined once (by the earlier feature) rather than extended past each other.
Polygons and points in the layer are left untouched.

Report: `dangles_found`, `extended`, `trimmed`, `unresolved`,
`features_changed`.

Note: `check_line_dangles` only treats an endpoint as connected when it meets
another endpoint. An end extended onto the middle of another line (a
T-junction) is therefore still listed by that check, even though it now lies
exactly on a vertex of the other line.

### Clean coverage (`--clean-coverage`, `clean_coverage(gdf, max_gap_area=None)`)

The boundaries of the polygons involved in overlaps or gaps, plus their
direct neighbours, are noded and polygonized into faces.

- **Overlaps**: a face covered by two or more polygons is given to the
  polygon whose non-overlapping part shares the longest boundary with it.
  Ties go to the larger polygon, then to the earlier row.
- **Gaps**: an enclosed hole between polygons is given to the neighbour with
  the longest shared edge (same tie-break). With `--max-gap-area`, larger gaps
  stay open and are counted in `gaps_skipped_too_large`. A hole that touches
  only one polygon is that polygon's own hole (a courtyard, a lake) and is
  kept; it is counted in `holes_kept`.

Each rebuilt polygon is the union of its faces, so neighbours share their
borders vertex for vertex. Attributes, row order and the ring orientation of
the input are kept. A polygon that loses all of its area (for example an exact
duplicate, or a polygon entirely inside another) is dropped and its index is
listed in `removed_indices`. The pass repeats (up to 3 times) until no overlap
or fillable gap remains. Non-polygon rows are left untouched.

After cleaning, `check_overlapping_polygons` and `check_coverage_gaps` report
no issues, except for kept single-polygon holes and gaps larger than
`--max-gap-area`, which `check_coverage_gaps` still lists.

Report: `overlaps_found`, `overlap_faces_resolved`, `overlap_area_resolved`,
`gaps_found`, `gaps_filled`, `gap_area_filled`, `gaps_skipped_too_large`,
`holes_kept`, `features_changed`, `features_removed`, `removed_indices`,
`passes`, `coverage_valid` (from `shapely.coverage_is_valid`).

### Coverage simplify (`--coverage-simplify`, `coverage_simplify(gdf, tolerance, preserve_boundary=False)`)

Uses `shapely.coverage_simplify`, which simplifies each shared border once and
applies the result to both neighbours. The plain `--simplify` flag simplifies
every polygon on its own and can open gaps or create overlaps where a node of
one polygon sits in the middle of a neighbour's edge; `--coverage-simplify`
does not. `preserve_boundary=True` (Python only) keeps the outer boundary of
the coverage unchanged.

The input should be a valid coverage. When `shapely.coverage_is_valid` says it
is not, the operation still runs and adds a warning to the report; run
`--clean-coverage` (or `--snap`) in the same command to fix that first.

Requires shapely 2.1 or newer (GEOS 3.12). On older versions a `RepairError`
explains how to upgrade.

Report: `input_coverage_valid`, `features_changed`, `original_vertices`,
`simplified_vertices`, `vertices_reduced`, `warnings`.

## Python API

```python
from geolint.core.repair import (
    snap_vertices, snap_to_layer, fix_dangles, clean_coverage,
    coverage_simplify, run_repairs, RepairError,
)

gdf, report = clean_coverage(gdf, max_gap_area=10.0)
gdf, operations = run_repairs(gdf, snap=0.01, clean=True, simplify_coverage=5)
```

Every function returns `(GeoDataFrame, report_dict)` and never modifies its
input. Invalid arguments (non-positive tolerance, CRS mismatch, old shapely)
raise `RepairError`, a subclass of `ValueError`.

## Limitations

- Snapping is vertex based. Two parallel edges that are closer than the
  tolerance but have no vertices near each other are not merged.
- `fix_dangles` only extends along the direction of the last segment. An end
  that stops near a line at a sharp angle may need a larger tolerance or
  `--snap`.
- `clean_coverage` decides exact ties by row order, so in that rare case the
  outcome depends on feature order.
- These operations are available on `geolint fix` only, not on `batch`, the
  shell or the web UI.
