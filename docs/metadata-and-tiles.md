# Metadata and vector tile archives

GeoLint can validate geospatial metadata records (ISO 19115 / 19139, ISO 19115-3,
FGDC CSDGM and STAC), compare them against the data they describe, generate a
metadata skeleton from a dataset, and validate MBTiles and PMTiles v3 vector tile
archives. Everything runs offline with the Python standard library plus the
packages GeoLint already depends on.

## Commands

```bash
# Validate a metadata record (format is auto-detected)
geolint metadata check META.xml
geolint metadata check item.json            # STAC Item / Collection / Catalog

# Also compare the record with the dataset it describes
geolint metadata check META.xml --dataset roads.gpkg

# Generate a skeleton filled from the data, with TODO placeholders for the rest
geolint metadata generate roads.gpkg -o roads.xml \
    --standard iso19139 --title "Roads" --abstract "Road centrelines" \
    --contact-email gis@example.org
geolint metadata generate roads.gpkg --standard fgdc > roads-fgdc.xml

# Validate a tile archive
geolint tiles city.pmtiles
geolint tiles city.mbtiles --json
```

`metadata check` and `tiles` share these options:

| Option | Meaning |
| --- | --- |
| `--json` | Print the full report (every check plus the derived `findings`) as JSON |
| `--sarif PATH` | Write failing checks as SARIF 2.1.0 for GitHub code scanning |
| `--config PATH` | Use this geolint config (otherwise auto-discovered in the current directory) |
| `--strict` | Exit non-zero on warning-severity failures too |

`tiles` also accepts `--max-decode N` (default 2000): at most N MBTiles tiles are
fully decompressed; the rest get a cheap magic-byte check.

`metadata generate` options: `-o/--output` (default stdout), `--standard
iso19139|fgdc` (default `iso19139`), `--title` (default: file name),
`--abstract`, `--contact-email`.

### Exit codes

* `0`: no error-severity check failed (warnings allowed unless `--strict`).
* `1`: at least one error-severity check failed, the file could not be read or
  recognized, or an input path does not exist.

## Reports

Every check returns the same result shape used by conformance profiles
(`geolint validate --profile`):

```json
{"check_id": "iso19115.bbox_valid", "title": "Geographic bounding box valid",
 "severity": "error", "status": "fail", "message": "south (20.0) greater than north (10.0)",
 "violation_count": 1, "sample": ["south (20.0) greater than north (10.0)"]}
```

`status` is one of `pass`, `fail`, `skip` (not applicable or prerequisite
missing) and `error` (the check itself raised). The report adds `standard`,
`valid` (no failing error-severity check) and a `summary` with counts.

Failing results become findings with the id `metadata.<check_id>` or
`tiles.<check_id>`, so they flow into the usual exit code, SARIF and baseline
machinery. In `geolint.toml` you can switch a whole family off or override a
single check:

```toml
[severity]
metadata = "off"                                  # silence all metadata checks
"metadata.iso19115.topic_category" = "error"      # promote one check
"tiles.mbtiles.duplicate_content" = "off"         # quote dotted ids in TOML

[thresholds]
metadata_bbox_tolerance_deg = 0.01   # allowed overshoot of data beyond the declared bbox
metadata_bbox_max_ratio = 10         # declared bbox area / data bbox area before warning
```

### Placeholders

Values starting with `TODO` (as written by `metadata generate`) are reported as
failing with `warning` severity and `"placeholder": true`, whatever the normal
severity of that element. A freshly generated file therefore passes without
errors but lists every field still to be filled in, and `--strict` fails until
they are edited. The `*.placeholders` check counts all remaining `TODO` values,
including ones in elements that have no dedicated check (for example FGDC
attribute definitions).

## ISO 19115 / 19139 and ISO 19115-3

Elements are matched by local name, so the 19139 (`gmd`/`gco`) and 19115-3
(`mdb`, `cit`, `mri`, ...) encodings share the rule set. A record wrapped in
another element (such as a CSW `GetRecordByIdResponse`) is found automatically.

| Check id | Severity | What it checks |
| --- | --- | --- |
| `iso19115.title` | error | citation title present |
| `iso19115.abstract` | error | abstract present |
| `iso19115.date` | error | citation date present and a valid ISO 8601 date/date-time |
| `iso19115.metadata_date` | error | `dateStamp` (19139) or `dateInfo` (19115-3) valid |
| `iso19115.contact` | error | a responsible party with an organisation, individual or position name |
| `iso19115.contact_email` | warning | a syntactically valid contact e-mail |
| `iso19115.topic_category` | warning | present and a valid `MD_TopicCategoryCode` value |
| `iso19115.keywords` | warning | at least one keyword |
| `iso19115.bbox` | warning | a geographic bounding box is declared |
| `iso19115.bbox_valid` | error | bbox numbers within range, south <= north, west <= east unless the box crosses the antimeridian |
| `iso19115.reference_system` | warning | a reference system code |
| `iso19115.lineage` | warning | lineage statement |
| `iso19115.constraints` | warning | use/access constraints with some content |
| `iso19115.distribution_format` | warning | distribution format name |
| `iso19115.file_identifier` | warning | file / metadata identifier present and UUID-like |
| `iso19115.language` | warning | ISO 639 language code |
| `iso19115.placeholders` | warning | no `TODO` values remain |

A bbox with west > east is accepted as an antimeridian crossing only when west
is in the eastern hemisphere and east in the western one (for example 170 to
-170).

## FGDC CSDGM

| Check id | Severity | What it checks |
| --- | --- | --- |
| `fgdc.title`, `fgdc.originator` | error | `idinfo/citation/citeinfo/title`, `origin` |
| `fgdc.pubdate` | error | `pubdate` as YYYY, YYYYMM or YYYYMMDD (or Unknown / Unpublished material) |
| `fgdc.abstract`, `fgdc.purpose` | error | `idinfo/descript` |
| `fgdc.time_period` | error | `timeperd/timeinfo` single, multiple or range dates valid, begdate <= enddate, `current` present |
| `fgdc.status` | error | `progress` is Complete, In work or Planned; `update` present |
| `fgdc.bbox` | error | `spdom/bounding` present and valid |
| `fgdc.keywords` | error | theme keywords with a thesaurus (`themekt`) |
| `fgdc.access_constraints`, `fgdc.use_constraints` | error | `accconst`, `useconst` |
| `fgdc.metadata_date` | error | `metainfo/metd` valid |
| `fgdc.metadata_contact` | error | `metainfo/metc/cntinfo` with a person or organization |
| `fgdc.contact_email` | warning | valid contact e-mail |
| `fgdc.metadata_standard` | warning | `metstdn` and `metstdv` |
| `fgdc.reference_system` | warning | `spref/horizsys` present |
| `fgdc.placeholders` | warning | no `TODO` values remain |

## Dataset consistency (`--dataset`)

| Check id | Severity | What it checks |
| --- | --- | --- |
| `consistency.bbox_extent` | error | the data (reprojected to WGS84) does not extend beyond the declared bbox by more than `metadata_bbox_tolerance_deg` |
| `consistency.bbox_oversized` | warning | the declared bbox area is at most `metadata_bbox_max_ratio` times the data extent |
| `consistency.crs` | error | the declared reference system matches the data CRS (EPSG codes in `EPSG:n`, URN and `http://www.opengis.net/def/crs/EPSG/0/n` forms; FGDC falls back to geographic vs planar) |
| `consistency.feature_count` | warning | declared `geometricObjectCount` (ISO) or `ptvctcnt` (FGDC) equals the row count |
| `consistency.dataset` | error | only reported when the dataset cannot be loaded |

Checks are skipped when the needed facts are missing (no declared bbox, data
without CRS, empty data). Antimeridian-crossing declared boxes are handled by
shifting western-hemisphere features by 360 degrees before comparing. For STAC
the declared bbox is the Item `bbox` or the first Collection extent bbox, and
the reference system comes from `proj:epsg` / `proj:code` when present.

## Metadata generation

`metadata generate` reads the dataset and fills in:

* the WGS84 bounding box (geometries reprojected, not just bbox corners),
* the CRS as `EPSG:n` (or a placeholder naming the CRS when it has no EPSG code),
* geometry type (ISO `MD_GeometricObjectTypeCode` / FGDC SDTS type) and feature count,
* the attribute list: in ISO as `supplementalInformation` plus an
  `MD_FeatureCatalogueDescription`; in FGDC as full `eainfo/detailed` entity and
  attribute entries, with numeric ranges (`rdom`) for numeric columns,
* distribution format from the file extension,
* dates: the metadata date is today; the citation/creation date is the file's
  modification date (the best proxy available locally),
* a random UUID file identifier (ISO), title, abstract and e-mail from the flags.

Everything else (language, topic category, keywords, lineage, constraints,
organisation names, FGDC status and purpose) is written as a `TODO: ...`
placeholder. The generated file passes `metadata check` with warnings only.

## STAC

Auto-detected for JSON whose `type` is `Feature` (with `stac_version`, `links`
or `assets`), `Collection` or `Catalog`. Validation is structural: no network
access, no JSON Schema and no extension schemas.

| Check id | Applies to | Severity | What it checks |
| --- | --- | --- | --- |
| `stac.type` | all | error | correct `type` value |
| `stac.stac_version` | all | error | present, semantic version string |
| `stac.id` | all | error | non-empty string |
| `stac.extensions` | all | warning | `stac_extensions` is an array of schema URLs |
| `stac.links` | all | error | array of objects with string `rel` and `href` |
| `stac.geometry` | Item | error | GeoJSON geometry (parsable, non-empty, valid) or null |
| `stac.bbox` | Item | error | required with a geometry; 4 or 6 numbers in range; matches geometry bounds within 1e-6 deg |
| `stac.properties` | Item | error | an object |
| `stac.datetime` | Item | error | `datetime` RFC 3339, or null with both `start_datetime` and `end_datetime`; start <= end; `created`/`updated` valid |
| `stac.assets` | Item (required), Collection | error | object of assets each with an `href` |
| `stac.collection` | Item | warning | `collection` set when a `rel=collection` link exists |
| `stac.description` | Collection, Catalog | error | non-empty description |
| `stac.license` | Collection | error | license string |
| `stac.extent` | Collection | error | `spatial.bbox` list of valid bboxes, `temporal.interval` list of `[start, end]` RFC 3339 or null, start <= end |
| `stac.pystac` | all | warning | when `pystac` is installed, `pystac.read_dict` accepts the object; skipped otherwise |

## Vector tile archives

The format is detected from magic bytes (`PMTiles` or `SQLite format 3`), then
from the extension.

### MBTiles

| Check id | Severity | What it checks |
| --- | --- | --- |
| `mbtiles.sqlite` | error | file opens as SQLite (read-only) |
| `mbtiles.schema` | error | `metadata(name, value)` and `tiles(zoom_level, tile_column, tile_row, tile_data)` tables or views |
| `mbtiles.metadata_required` | error | `name` and `format` keys |
| `mbtiles.format` | warning | format is pbf, png, jpg or webp (or a media type) |
| `mbtiles.bounds` | error | four numbers, valid lon/lat ranges, west <= east, south <= north (missing bounds is a warning) |
| `mbtiles.center` | warning | lon,lat,zoom inside bounds and the zoom range |
| `mbtiles.zoom_range` | error | integer minzoom/maxzoom within 0..30, min <= max |
| `mbtiles.zoom_levels` | warning | zoom levels present in `tiles` equal minzoom..maxzoom |
| `mbtiles.tile_rows` | error | column and row within 0..2^z-1 |
| `mbtiles.tms_flip` | warning | tiles fall inside the declared bounds in the declared scheme (TMS by default); flags tables whose rows only fit when y-flipped |
| `mbtiles.empty_tiles` | warning | NULL or zero-length `tile_data` |
| `mbtiles.tile_decode` | error | pbf tiles are gzip/zlib (and decompress) or raw MVT; png/jpg/webp have the right signature |
| `mbtiles.duplicate_coords` | error | repeated zoom/column/row |
| `mbtiles.duplicate_content` | info | identical tile blobs (deduplication opportunity) |
| `mbtiles.vector_layers` | error | pbf tilesets carry `json` metadata with a `vector_layers` array (string `id`, `fields` object) |

### PMTiles v3

The 127-byte header and the varint-encoded directories are parsed directly.
Directories and metadata compressed with gzip or none are always readable;
brotli and zstd need the optional `brotli` / `zstandard` modules, and the
dependent checks are skipped without them.

| Check id | Severity | What it checks |
| --- | --- | --- |
| `pmtiles.header` | error | at least 127 bytes, magic `PMTiles`, spec version 3 |
| `pmtiles.sections` | error | root, metadata, leaf and data sections lie within the file and after the header; header plus root directory within the first 16 KiB |
| `pmtiles.zoom` | error | min_zoom <= max_zoom <= 30, center zoom inside |
| `pmtiles.bounds` | error | e7 bounds are valid lon/lat with min <= max; center inside bounds |
| `pmtiles.tile_type` | error | known tile type (unknown, mvt, png, jpeg, webp, avif) |
| `pmtiles.compression` | error | known internal (not "unknown") and tile compression |
| `pmtiles.root_directory` | error | root directory decompresses and decodes with no trailing bytes |
| `pmtiles.entries` | error | following leaf directories (max depth 4): tile ids strictly increasing, every entry inside the tile data section, no zero-length entries, leaf pointers inside the leaf section |
| `pmtiles.tile_zoom` | warning | every tile id falls in min_zoom..max_zoom |
| `pmtiles.counts` | warning | addressed tiles, tile entries and tile contents match the header when the header sets them |
| `pmtiles.metadata` | error | JSON metadata section decompresses and parses to an object |
| `pmtiles.vector_layers` | warning | MVT archives declare `vector_layers` |

## Python API

```python
from geolint.core.metadata import check_metadata, generate_metadata
from geolint.core.stac import check_stac_dict
from geolint.core.tiles import check_tiles
from geolint.core.findings import collect_findings, exit_code

report = check_metadata("roads.xml", dataset="roads.gpkg")
findings = collect_findings({"metadata": report})
xml_text = generate_metadata("roads.gpkg", standard="fgdc", title="Roads")
tiles_report = check_tiles("city.pmtiles")
```

## Limitations

* XML is checked against the rules above, not against the official XSD schemas.
* STAC validation is structural only; extension fields are not validated.
* MVT tile contents are checked for compression and framing, not decoded into
  features.
* PMTiles archives using brotli or zstd internal compression need extra
  modules for directory checks.
