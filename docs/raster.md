# Raster support

GeoLint can lint, inspect and repair rasters (GeoTIFF, Cloud Optimized GeoTIFF
and any other format GDAL reads) with the `geolint raster` command group.

Raster support lives in the optional `raster` extra:

```bash
pip install "geolint[raster]"     # adds rasterio>=1.3
```

Without it, the rest of GeoLint works as before, and `geolint raster ...` prints
an install hint and exits with status 1.

## Commands

### `geolint raster validate`

```bash
geolint raster validate FILE [FILE ...] [--json] [--sarif PATH] [--config geolint.toml]
                        [--strict] [--require-cog] [--no-cog] [--consistency]
                        [--baseline PATH] [--write-baseline PATH] [-v]
```

Runs every per-file check below on each file and prints failed checks plus a
statistics line per band. `-v` also lists passing and skipped checks.

| Flag | Effect |
| --- | --- |
| `--json` | Print the full report (per-file results, statistics, findings) as JSON |
| `--sarif PATH` | Write findings as SARIF 2.1.0; each result points at the file it concerns |
| `--config PATH` | Use this config; otherwise `geolint.toml` / `.geolint.toml` / `.geolint.yml` in the current directory is used |
| `--strict` | Warnings also fail the run |
| `--require-cog` | Report `raster_cog` failures as errors (and non-GeoTIFF inputs as failures) |
| `--no-cog` | Skip the COG layout checks |
| `--consistency` | Also compare all files with each other (see below) |
| `--baseline` / `--write-baseline` | Suppress known findings, same format as `geolint validate` |

Exit status: `1` when any file cannot be opened or any finding has severity
`error` (or `warning` with `--strict`), otherwise `0`. Unlike the vector
`validate` command, severity gating is always on for rasters.

### `geolint raster info`

```bash
geolint raster info FILE [--json]
```

Prints driver, size, band count, data types, CRS, geotransform, resolution,
bounds (native and WGS84), nodata, block size, overviews, compression and the
COG layout flag. No pixels are read.

### `geolint raster fix`

```bash
geolint raster fix IN -o OUT [--to-cog] [--set-nodata V] [--assign-crs EPSG:X]
                   [--compress deflate|lzw|zstd] [--json]
```

* `--to-cog` writes the output with GDAL's COG driver (tiled, internal
  overviews, IFDs first) and then validates it with the same logic as the
  `raster_cog` check. The command exits with status 1 if verification fails.
* `--set-nodata V` declares `V` as nodata on every band (`nan` is allowed for
  float data). Pixel values are not rewritten. The value must fit the data
  type, so `--set-nodata -1` on a `uint16` raster is refused.
* `--assign-crs` sets the CRS without reprojecting.
* `--compress` picks the codec (the COG driver defaults to LZW otherwise; a
  plain GeoTIFF copy keeps the input's compression).

Pixels are streamed by GDAL; the input is never loaded into memory as a whole.
When CRS or nodata change together with `--to-cog`, the edits are applied to a
temporary GeoTIFF next to the output first, so the COG driver builds its
overviews with the new nodata value. In-place edits (output equal to input)
are refused.

## Checks

All results use the same shape as conformance profiles:
`{check_id, title, severity, status, message, details}` with status `pass`,
`fail`, `skip` or `error`, plus `file`, `band` and a `fingerprint` for
baselines (`check_id:path[:bandN]`, using the path as given on the command
line, so run CI from a stable working directory with relative paths).

| Check id | Default | What it flags |
| --- | --- | --- |
| `raster_unreadable` | error | GDAL cannot open the file, or it has no bands (for example a NetCDF/HDF container: validate its subdatasets) |
| `raster_crs_missing` | error | No CRS (a GCP CRS counts as a CRS) |
| `raster_georef_missing` | error | No geotransform, GCPs or RPCs (identity transform) |
| `raster_rotated` | warning | Transform is rotated/sheared or south-up (positive y pixel size) |
| `raster_pixel_not_square` | info | `abs(xres - yres) / max(xres, yres)` above `raster_pixel_square_tolerance` |
| `raster_extent_outside_crs` | warning | WGS84 bounds exceed the CRS area of use by more than `raster_extent_margin_deg`, or cannot be transformed |
| `raster_nodata_missing` | warning | A band has no nodata and no mask/alpha band; the message suggests a value when the border is dominated by a typical fill value |
| `raster_nodata_out_of_range` | error | The stored nodata cannot be represented by the band data type (300 on `uint8`, 1.5 on `int16`, NaN on integers). rasterio hides such values, so GeoLint reads them back from GDAL directly |
| `raster_nodata_conflict` | info | Heuristic, see below |
| `raster_all_nodata` | error | Every pixel of a band equals the nodata value |
| `raster_empty_band` | error | A band has no valid pixel for another reason: all NaN or fully masked |
| `raster_constant_band` | info | All valid pixels of a band have the same value |
| `raster_nan_without_nodata` | warning | A float band contains NaN but its nodata is unset or not NaN |
| `raster_cog` | warning (`error` with `--require-cog`) | Cloud Optimized GeoTIFF layout problems, see below |
| `raster_cog_uncompressed` | info | GeoTIFF without compression |

Alpha bands are not checked as data bands, and they count as the validity
mask for the other bands.

### Statistics and large rasters

Each band gets `min`, `max`, `mean`, `std`, `valid_count`, `nodata_count`,
`masked_count` and `nan_count`, computed over valid, non-NaN pixels. Pixel
checks and statistics read each band once at a bounded size: when
`width * height` exceeds `raster_stats_max_pixels` (default 1,000,000), the
band is read with a reduced `out_shape`, which lets GDAL use the closest
overview. Those results are approximate and carry `"sampled": true` and the
`read_shape`. Raise the threshold for exact results on big files.

### Nodata conflict heuristic

`raster_nodata_conflict` (info by default) fires on either of two simple
signals, both evaluated on the (possibly decimated) band read:

1. **Mask disagreement.** The band has a nodata value and also an internal
   mask or alpha band, and more than `raster_nodata_conflict_ratio` (default
   1%) of the pixels are nodata-valued but marked valid by the mask, or the
   reverse.
2. **Fill mismatch.** At least `raster_edge_fill_ratio` (default 50%) of the
   pixels on the outer border share one typical fill value (0, -9999, -32768,
   -32767, 255, 65535, -99999, -1e10, or the data type's min/max) that differs
   from the declared nodata. This usually means the declared nodata does not
   match the fill actually used outside the footprint.

### Cloud Optimized GeoTIFF (`raster_cog`)

The checks are equivalent to GDAL's `validate_cloud_optimized_geotiff.py`,
implemented on top of rasterio:

* the file is a GeoTIFF and its overviews are internal (no `.ovr` sidecar);
* rasters larger than 512 px in either dimension are tiled (a strip as wide as
  the image and wider than 1024 px is an error, as in GDAL; other striped
  layouts above 512 px are reported as a warning) and have overviews;
* each overview is smaller than the previous level and tiled too;
* the main IFD is at the start of the file (byte 8, 16 for BigTIFF, or right
  after GDAL's structural metadata header), and overview IFDs follow in order;
* image data comes after the IFDs, smallest overview first and full
  resolution last.

The `LAYOUT=COG` item of the `IMAGE_STRUCTURE` metadata domain (set by GDAL
for files written by its COG driver) is reported in the details; a file that
declares it but fails the structural checks, or whose header says
`KNOWN_INCOMPATIBLE_EDITION=YES`, is reported as edited after creation.

`raster_cog` fails on GDAL's errors and on its warnings (missing overviews,
striped layout), so a GDAL "valid with warnings" file still needs attention.
Non-GeoTIFF inputs are skipped unless `--require-cog` is given. Not checked:
GDAL's optional `--full-check` (per-block leader/trailer bytes) and mask band
IFD ordering. Header-based checks need a local file; for `/vsi...` or URL
inputs the main IFD position is not verified (`main_ifd_unverified` in the
details).

## Consistency across a set (`--consistency`)

```bash
geolint raster validate tiles/*.tif --consistency
```

The first readable file is the reference. Every other file is compared with it
and each mismatch is reported on the mismatching file:

| Check id | Default | Rule |
| --- | --- | --- |
| `raster_consistency_crs` | error | Same CRS |
| `raster_consistency_resolution` | error | Same pixel size within `raster_resolution_tolerance` (relative, default 1e-6) |
| `raster_consistency_dtype` | error | Same data type per band |
| `raster_consistency_band_count` | error | Same number of bands |
| `raster_consistency_nodata` | warning | Same nodata per band (NaN equals NaN) |
| `raster_consistency_alignment` | error | Origins differ by a whole number of pixels, within `raster_alignment_tolerance` pixels (default 0.01). Only evaluated when CRS and resolution match and neither grid is rotated |

## Configuration

Every check id above is in GeoLint's default severity table, so `geolint.toml`
can change or disable it:

```toml
[severity]
raster_nodata_missing = "error"
raster_cog = "error"          # same effect as --require-cog
raster_constant_band = "off"

[thresholds]
raster_stats_max_pixels = 4000000
raster_pixel_square_tolerance = 1e-4
raster_extent_margin_deg = 1.0
raster_nodata_conflict_ratio = 0.01
raster_edge_fill_ratio = 0.5
raster_resolution_tolerance = 1e-6
raster_alignment_tolerance = 0.01
```

## Python API

```python
from geolint.raster.checks import validate_raster, check_consistency
from geolint.raster.cog import validate_cog
from geolint.raster.fix import fix_raster
from geolint.raster.info import raster_info
from geolint.core.findings import collect_findings

report = validate_raster("dem.tif", require_cog=True)
findings = collect_findings({"raster": {"files": [report]}})
```

`collect_findings` reads failed results from a report's `raster` section
(`files[*].checks` and `consistency.checks`), so exit codes, SARIF and
baselines behave the same as for vector data.
