# Review workflow and scaling

This page covers three features for working with real-world data at scale:

* **Per-feature exceptions**: accept individual flagged features, with a recorded reason, while the rest of the check keeps gating CI.
* **`--workers N`**: run the expensive pairwise topology checks, and batch runs, on several CPU cores.
* **`--sample N`**: validate a spatially stratified random sample for a quick look at very large data.

## Per-feature exceptions

A baseline (`--baseline` / `--write-baseline`) suppresses a whole finding, for example "all overlapping polygons". Exceptions are finer grained: each entry accepts **one feature for one check**. If a second feature starts overlapping tomorrow, the finding comes back.

### The exceptions file

Exceptions live in `.geolint-exceptions.json` in the working directory (commit it next to your data). Pick another file with `--exceptions PATH` on `validate`, `--file PATH` on the `exceptions` commands, or in config:

```toml
# geolint.toml
[exceptions]
file = "qa/exceptions.json"   # relative to the config file
id_column = "parcel_id"       # key features by this column
```

```json
{
  "version": 1,
  "id_column": "parcel_id",
  "exceptions": [
    {
      "check_id": "slivers",
      "feature": "id:parcel_id=4711",
      "reason": "Survey artefact along the river, accepted by the GIS lead",
      "author": "dana",
      "created": "2026-11-02",
      "expires": "2027-06-30"
    }
  ]
}
```

`check_id`, `feature` and `reason` are required. `expires` is optional; an exception applies through its expiry date and is ignored from the next day.

### How features are identified

Each exception stores a **feature key** that survives typical data churn:

| Key | When it is used | Survives |
| --- | --- | --- |
| `id:<column>=<value>` | an id column is set (`--id-column`, config `[exceptions] id_column`, or the file's `id_column`) | geometry edits, reordering |
| `geom:<hash>` | default | row reordering, attribute edits |
| `row:<n>` | last resort, for null/empty geometries without an id | nothing (0-based row position) |

The geometry hash is taken from the normalized geometry, so a different starting vertex or ring orientation gives the same key. Identical geometries (and repeated id values) get `#2`, `#3`... suffixes in row order so each feature has its own key. Editing a feature's geometry changes its hash; the old exception then shows up as stale.

### Commands

```bash
# Accept row 17 (0-based, the same numbers findings and the error layer use)
geolint exceptions add parcels.gpkg --check slivers --feature 17 \
    --reason "Survey artefact" --author dana --expires 2027-06-30

# Key by an id column instead of the geometry hash
geolint exceptions add parcels.gpkg --check overlapping_polygons --feature 4711 \
    --id-column parcel_id --reason "Shared easement, overlap is intended"

geolint exceptions list            # add --json for machine-readable output
geolint exceptions remove --index 0
geolint exceptions remove --check slivers --feature id:parcel_id=4711
geolint exceptions remove --feature 17 --data parcels.gpkg     # resolve a row number
geolint exceptions prune parcels.gpkg              # drop stale exceptions
geolint exceptions prune parcels.gpkg --expired    # ...and expired ones
geolint exceptions prune parcels.gpkg --dry-run
```

`--feature` accepts a 0-based row number, an id value (with an id column), or a full key (`id:...`, `geom:...`, `row:...`). Adding an exception for a check and feature that already has one replaces it. `add` refuses unknown check ids and checks that describe the whole dataset (`mixed_types`, `crs_missing`, `null_attributes`, `shapefile_field_names`, `coverage_gaps`); use a baseline for those. `contract.*` and `conformance.*` ids are accepted.

### What happens during `geolint validate`

If an exceptions file is present (or given with `--exceptions`), each active exception is matched to a feature of the loaded data and then:

* For per-feature checks GeoLint re-evaluates the check on that exact feature, so an exception works even when the feature is not among the 20 sample locations stored on the finding.
* The finding's `count` drops by the number of excepted items. For most checks that is one per feature; for `overlapping_polygons` it is every overlapping pair involving an excepted feature (a pair shared by two excepted features counts once), for `line_dangles` the feature's dangling endpoints, and for `pseudo_nodes` the pseudo-nodes it touches. The message is updated, e.g. `3 invalid geometries (2 excepted)`, and excepted rows are removed from `locations`.
* A finding whose count reaches zero is dropped, so exit codes, `findings_summary`, SARIF and `--write-baseline` all see the reduced set. Exceptions are applied before the baseline.
* `contract.*` / `conformance.*` findings are matched against the rows listed in the finding's locations.
* An expired exception is ignored, and an `exception_expired` finding (severity **warning**) lists it.
* An exception that matches no flagged feature (feature gone, edited, fixed, or the check is off) produces an `exception_stale` finding (severity **info**). `geolint exceptions prune DATA` removes such entries.

Both housekeeping severities can be changed in `[severity]` like any other check id. The JSON report gains an `exceptions` block (`applied`, `excepted_units`, `suppressed_findings`, `expired`, `stale`). The `--error-layer` output still shows every flagged sample feature, including excepted ones, so reviewers can see them.

## Parallel checks: `--workers N`

```bash
geolint validate big_parcels.gpkg --workers 8
geolint batch tiles/*.gpkg -o out/ --workers 8
```

With `validate`, the pairwise topology checks are split into spatial tiles and run in a process pool:

* **overlapping polygons**: tiles come from a grid whose edges are quantiles of the feature centres, so dense areas get smaller tiles. A polygon joins every tile its bounding box touches; a pair seen by several tiles is counted only by the tile containing the lower-left corner of the two bounding boxes' intersection, so boundary pairs are never double counted.
* **line dangles with a snap tolerance** (`[thresholds] dangle_tolerance > 0`): endpoints are tiled with a halo of twice the tolerance.

The output is identical to the serial run (the test suite compares them on random data). If anything fails in the parallel path, such as a GEOS error on an invalid polygon, GeoLint re-runs the serial check, so you get the serial result or the serial error.

Not parallelized:

* **coverage gaps** need one union of the whole coverage. A union assembled from per-tile pieces differs from the global union in the last floating-point bits, which would break the identical-results guarantee, so this check stays serial and keeps its 20,000 polygon cap.
* exact-match dangles (tolerance 0) and pseudo-nodes are linear-time hash counts and stay serial; only their caps change.

Inputs below 2,000 candidate features run serially because starting the pool costs more than it saves.

**Raised feature caps.** With `--workers N` the safety caps are multiplied by `N`, up to 10 times the serial cap:

| Check | Serial cap | Cap with `--workers N` |
| --- | --- | --- |
| overlapping polygons | 20,000 | 20,000 x min(N, 10), at most 200,000 |
| line dangles, pseudo-nodes | 50,000 | 50,000 x min(N, 10), at most 500,000 |
| coverage gaps | 20,000 | unchanged |

`--force` still runs past any cap.

With `batch`, `--workers N` validates the input files in N processes. Reports and outputs keep the input order and match a serial run.

Python API: `run_checks(gdf, workers=4)` (keyword-only, default 1), `run_validation(path, workers=4)`, and `geolint.core.validate_files(paths, workers=4)`.

Workers use the `forkserver` start method where available (the Python 3.14 default on Linux) and `spawn` elsewhere. Set `GEOLINT_MP_START=fork|forkserver|spawn` to override. If you call the Python API with `workers > 1` from a script, put the call under `if __name__ == "__main__":`, as for any multiprocessing code.

## Sampling: `--sample N`

```bash
geolint validate national_buildings.parquet --sample 50000
```

Runs every check on a random sample of `N` features instead of the whole dataset. The sample is **spatially stratified**: the extent is divided into a grid of up to 64 x 64 cells, each cell contributes features in proportion to its share of the data, and null/empty geometries form their own stratum. The seed is fixed, so repeated runs pick the same sample.

Sampled results are clearly marked:

* text output prints `SAMPLED RESULTS: checks ran on N of M features ...`;
* the report's `warnings` include `Results are SAMPLED: ...`;
* `validation.sample` holds the method, population, sample size, seed and strata, and `validation.sampled_feature_count` the sample size (`feature_count` stays the full count).

Counts in findings describe the sample, so use sampling for a quick look, then run without `--sample` (optionally with `--workers`) for the real gate. When `N` is at least the feature count, the full data is checked. Geometry- and id-keyed exceptions still apply to sampled runs; an exception whose feature is not in the sample is counted under `exceptions.not_in_sample` and never reported as stale.

Python API: `run_validation(path, sample=50000, sample_seed=0)` and `geolint.core.stratified_sample(gdf, n, seed=0)`.
