# CRS diagnostics and datum transformations

GeoLint checks that the coordinates of a dataset agree with the CRS it
declares, lets you pick the datum transformation used for reprojection, and
reports compound, vertical and dynamic CRS details.

## Checks

The CRS checks run as part of `geolint validate` and appear under the `crs`
group of the JSON report (`checks.crs.<check_id>`). Each one reports
`applicable: false` (with a `reason`) when the dataset is empty, has no CRS,
or has no usable geometries, so a missing CRS only produces the existing
`crs_missing` finding.

| Check id | Default severity | What it catches |
| --- | --- | --- |
| `axis_order_swapped` | error | Geographic data stored as lat/lon instead of lon/lat |
| `crs_unit_mismatch` | warning | Coordinates whose magnitude does not match the CRS unit |
| `crs_extent_mismatch` | warning | Features outside the declared CRS's area of use (often a wrong `.prj`) |

Severities can be changed in `geolint.toml` like any other check:

```toml
[severity]
axis_order_swapped = "warning"
crs_extent_mismatch = "off"
```

### `axis_order_swapped`

Applies to geographic CRSs only. Three independent pieces of evidence are
combined into a confidence score; the check fires when the score reaches
`axis_swap_min_confidence` (default 0.7):

- **Impossible latitudes** (0.95): some y values are outside +/-90 while all
  x values fit within +/-90 and all y values within +/-180, so swapping makes
  every coordinate valid. This is the typical North American or Asian lat/lon
  mix-up.
- **Area of use** (0.85): for regional geographic CRSs (NAD83, ETRS89, ...),
  at most 10% of points fall inside the CRS area of use as stored and at least
  90% do after swapping.
- **Land mask** (0.75, or 0.6 with fewer than 10 distinct points, unused below
  3): at most 10% of points are on land as stored and at least 90% are after
  swapping. GeoLint ships a coarse 1-degree land mask derived from Natural
  Earth for this.

The report includes `confidence`, the `evidence` sentences, the land and
area-of-use fractions for both orientations, and `suggested_fix`. Repair with:

```bash
geolint fix data.gpkg -o fixed.gpkg --swap-axes
```

`--swap-axes` swaps x and y of every geometry, keeps Z values, keeps the CRS,
and leaves null and empty geometries untouched. It runs after `--assign-crs`
and before `--target-crs`.

**Limitations.** Symmetric data (for example points near the x = y diagonal)
cannot be told apart. Swapped European or African lon/lat in EPSG:4326 often
still lands on land (Central Asia, Arabia) and is not detected unless the CRS
is regional. Ocean datasets whose mirror image falls on land can be flagged;
raise `axis_swap_min_confidence` or lower the severity for such data.

### `crs_unit_mismatch`

- **Geographic CRS with projected-looking values**: at least 90% of
  coordinates outside the lon/lat range and magnitudes above 1000.
  Confidence 0.9.
- **Degrees in a projected CRS**: all values within +/-180 / +/-90, and either
  at most 10% of points fall in the CRS area of use as stored while at least
  90% do when read as lon/lat (0.85), or the stored points are at sea while the
  lon/lat reading is on land (0.75).
- **Feet versus metres**: metres stored in a foot-based CRS (State Plane
  ftUS, for example) or feet stored in a metre-based CRS, detected when only
  the rescaled coordinates fall inside the CRS area of use. Confidence 0.8.

The area-of-use comparisons use the `crs_extent_margin_deg` margin. The check
fires when the best interpretation reaches `crs_unit_min_confidence`
(default 0.7) and reports `crs_unit`, `suspected_unit`, `confidence` and
`evidence`.

### `crs_extent_mismatch`

Each feature's bounding box corners and centre are converted to lon/lat and
compared with the CRS area of use expanded by `crs_extent_margin_deg`
(default 5 degrees; UTM and national grids are routinely used a few degrees
beyond their official extent). A feature is outside when none of those points
is inside; coordinates outside the projection's domain count as outside.
Areas of use that cross the antimeridian (NAD83, NZGD2000, ...) are handled.

The finding count is the number of outside features, and its locations are
their row indices (so they show up in `--error-layer` and SARIF output). When
something is outside, `suggested_crs` lists likely CRSs from `infer_crs`
(excluding the declared one). When the axis-order or unit check also fired,
`likely_cause` names it.

### Thresholds

```toml
[thresholds]
crs_extent_margin_deg = 5.0      # degrees added around the CRS area of use
axis_swap_min_confidence = 0.7   # confidence needed for axis_order_swapped
crs_unit_min_confidence = 0.7    # confidence needed for crs_unit_mismatch
```

All three checks sample at most 5,000 features / 20,000 coordinates for the
heuristics; the extent check looks at every feature's bounding box with
vectorised transforms.

## Datum transformations

List the candidate operations between the input CRS and a target CRS:

```bash
geolint info nad27.gpkg --transformations EPSG:4326
geolint info nad27.gpkg --transformations EPSG:4326 --json
```

```
Transformations EPSG:4267 -> EPSG:4326 (area of interest [-100.0, 35.0, -99.5, 35.5]):
    #    accuracy  kind            grids     description
    0         7 m  transformation  -         NAD27 to WGS 84 (6)
    1        10 m  transformation  -         NAD27 to WGS 84 (4)
    2       1.5 m  transformation  MISSING   NAD27 to WGS 84 (67) (needs: us_noaa_conus.tif, us_noaa_okhpgn.tif)
```

The list comes from `pyproj.transformer.TransformerGroup` with the data's
lon/lat extent as area of interest, so PROJ ranks and filters operations for
that area. Each entry has `index`, `name`, `description`, `definition` (the
PROJ pipeline, in x/y axis order), `accuracy_m` (`null` when unknown, 0 for
pure conversions), `kind` (`conversion`, `transformation` or `ballpark`),
`is_ballpark`, `grids` and `grids_available`, and `selectable`. Operations
whose grids are not installed are listed last with `selectable: false` and
`missing_grids`.

Choose one when reprojecting:

```bash
# By index from the listing above
geolint fix nad27.gpkg -o out.gpkg --target-crs EPSG:4326 --transformation 1

# By PROJ pipeline (must work in x/y order, like the listed definitions)
PIPE=$(geolint info nad27.gpkg --transformations EPSG:4326 --json \
  | jq -r '.transformations.transformations[1].definition')
geolint fix nad27.gpkg -o out.gpkg --target-crs EPSG:4326 --transformation "$PIPE"

# Refuse ballpark-only operations
geolint fix nad27.gpkg -o out.gpkg --target-crs EPSG:4326 --no-ballpark
```

- An index refers to `geolint info INPUT --transformations TARGET` for the same
  input. Running `--swap-axes` or `--assign-crs` in the same `fix` call changes
  the data extent and can change the listing.
- Selecting an operation whose grids are missing fails with the grid names;
  install them with `projsync --file NAME` or set `PROJ_NETWORK=ON`.
- `--no-ballpark` without `--transformation` uses the best non-ballpark
  operation, and fails with a clear message when only a ballpark operation
  (a plain datum offset with unknown accuracy) exists.
- `--transformation` and `--no-ballpark` require `--target-crs`.

The reprojection report (`fix --json` / `--report`, under `transformation`)
now includes `transformation_used` (name, description, pipeline, accuracy,
kind, selection) and `transformation_accuracy_m`. Without
`--transformation`, the operation reported is the one PROJ picked for the
centre of the data (PROJ may pick per point when several apply).

Python API: `reproject_dataset(gdf, target, transformation=None,
allow_ballpark=True)`; helpers `list_transformations`,
`resolve_transformation` and `apply_transformer` live in
`geolint.core.crs_checks`.

## Compound, vertical and dynamic CRS details

`get_crs_info` (and therefore `geolint info`, JSON reports and the web UI)
gains these keys; existing keys are unchanged:

| Key | Meaning |
| --- | --- |
| `is_compound` | CRS has horizontal and vertical components |
| `horizontal_crs` | `{name, epsg, unit}` of the horizontal component |
| `vertical_crs` | `{name, epsg, unit, datum}` of the vertical component, or `null` |
| `datum` / `datum_ensemble` | Datum or datum ensemble name |
| `datum_ensemble_accuracy_m` | Ensemble accuracy (2 m for WGS 84) |
| `is_dynamic` | Horizontal or vertical datum is a dynamic reference frame (ITRF2014, WGS 84 (G1762), NN2000, ...) |
| `frame_reference_epoch` | The frame's reference epoch |
| `coordinate_epoch` | Epoch of the coordinates when known |
| `crs_warnings` | For example a dynamic CRS without a coordinate epoch |

pyproj 3.8 does not carry a coordinate epoch on CRS objects, so the epoch is
taken from `gdf.attrs["coordinate_epoch"]` when a caller sets it, and
`geolint info` reads it from GeoParquet metadata (`epoch` on the primary
geometry column). Other formats report `coordinate_epoch: null`.
